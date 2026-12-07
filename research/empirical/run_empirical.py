"""Reproduce the formal estimates and figures from the frozen local panel."""

import argparse
from importlib.metadata import version
import json
import os
import platform
import subprocess
from pathlib import Path

# Limit BLAS threads to leave CPU for the parallel tree ensembles.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager

from digitization_ecoml.composite import CHANGE, COMPOSITE, DIMENSIONS
from digitization_ecoml.modeling import modeling_config, modeling_inputs
from . import forest, nonlinearity, q1, q2, q3
from .common import SEED, prepare


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/empirical"
FIRST_ROUND = "a859bb38d1bb41f233953f9644583f50c924767a"


def set_plot_font():
    fonts = {item.name for item in fontManager.ttflist}
    chinese = next((font for font in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                                     "PingFang SC", "SimHei") if font in fonts), "sans-serif")
    plt.rcParams.update({"font.family": chinese, "axes.unicode_minus": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", action="append",
                        choices=("q1", "q2", "q3", "nonlinearity", "forest"),
                        help="Repeat to select parts. Omit to run the complete study.")
    args = parser.parse_args()
    set_plot_font()
    parts = args.part or ["q1", "q2", "q3", "nonlinearity", "forest"]
    config = modeling_config(ROOT)
    raw, history = modeling_inputs(ROOT / "Data")
    panel = prepare(raw, history, config)
    tables, figures = OUTPUT / "tables", OUTPUT / "figures"
    for output in (tables, figures):
        output.mkdir(parents=True, exist_ok=True)
    for part in parts:
        print(f"Running {part}", flush=True)
        if part == "nonlinearity":
            nonlinearity.run(panel, config, tables, figures)
        elif part == "forest":
            forest.run(panel, tables, figures)
        else:
            {"q1": q1, "q2": q2, "q3": q3}[part].run(panel, history, config, tables, figures)
    if not args.part:
        write_manifest(raw, history, config, panel)


def write_manifest(panel, history, config, prepared, *, execution="single invocation"):
    """Record completed parts, inputs and actual dependency versions."""
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    version_r = subprocess.check_output(
        [forest.rscript(), "--vanilla", "-e",
         'cat(paste(getRversion()), "; ", paste(packageVersion("grf")), sep="")'],
        text=True, cwd=ROOT,
    ).strip()
    manifest = {
        "code_commit": head,
        "first_round_baseline_commit": FIRST_ROUND,
        "panel": {"path": "Data/final/firm_year_panel.parquet", "rows": len(panel),
                  "firms": int(panel.stock_code.nunique()), "columns": len(panel.columns),
                  "years": [int(panel.year.min()), int(panel.year.max())]},
        "measurement": {"field": COMPOSITE, "source_dimensions": list(DIMENSIONS),
                        "weights": [1 / 3] * 3, "reference": "all complete firm-years in 2015–2023",
                        "scoring": "100 * (count below + 0.5 * count tied) / reference size",
                        "reference_rows": int(prepared[COMPOSITE].count()),
                        "reference_firms": int(prepared.loc[prepared[COMPOSITE].notna(), "stock_code"].nunique()),
                        "adjacent_pairs": int(prepared[CHANGE].count())},
        "parts": ["q1", "q2", "q3", "nonlinearity", "forest"],
        "execution": execution,
        "history": {"path": "Data/processed/controls.parquet", "rows": len(history)},
        "seed": SEED,
        "company_folds": config["validation_split"]["retrospective_group_folds"],
        "python": platform.python_version(),
        "python_packages": {pkg: version(pkg) for pkg in
                            ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "matplotlib")},
        "R_and_grf": version_r,
    }
    (OUTPUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
