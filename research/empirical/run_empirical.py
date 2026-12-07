"""Reproduce the formal estimates and figures from the frozen local panel."""

import argparse
from importlib import import_module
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

from digitization_ecoml.common import contracts
from digitization_ecoml.composite import CHANGE, COMPOSITE, DIMENSIONS
from digitization_ecoml.modeling import modeling_config, modeling_inputs
from . import forest, nonlinearity, q1, q2, q3
from .common import SEED, prepare


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/empirical"
FIRST_ROUND = "a859bb38d1bb41f233953f9644583f50c924767a"
BASELINE_PARTS = ("q1", "q2", "q3", "nonlinearity", "forest")
DEEP_PARTS = ("q33", "q34", "q35")


def set_plot_font():
    fonts = {item.name for item in fontManager.ttflist}
    chinese = next((font for font in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                                     "PingFang SC", "SimHei") if font in fonts), "sans-serif")
    plt.rcParams.update({"font.family": chinese, "axes.unicode_minus": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", action="append",
                        choices=(*BASELINE_PARTS, "q3_baseline", *DEEP_PARTS),
                        help="Repeat to select parts. Omit to run the complete study.")
    args = parser.parse_args()
    set_plot_font()
    parts = args.part or [*BASELINE_PARTS, *DEEP_PARTS]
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
        elif part == "q3_baseline":
            run_q3_baseline(panel, history, tables, figures)
        elif part in DEEP_PARTS:
            module = import_module(f".{part}", __package__)
            source = (panel, history) if part == "q35" else (panel,)
            module.run(*source, tables, figures)
        else:
            {"q1": q1, "q2": q2, "q3": q3}[part].run(panel, history, config, tables, figures)
    if not args.part:
        write_manifest(raw, history, config, panel)
    if all(part in parts for part in DEEP_PARTS):
        write_manifest(raw, history, config, panel, deep=True)


def run_q3_baseline(panel, history, tables, figures):
    outcomes = q3.clean_outcomes(panel)
    q3.heterogeneity(outcomes, tables, figures)
    q3.dynamics(outcomes, tables, figures)
    q3.mechanisms(outcomes, history, tables, figures)
    forest.run(panel, tables, figures)


def write_manifest(panel, history, config, prepared, *, execution="single invocation", deep=False):
    """Record completed parts, inputs and actual dependency versions."""
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    version_r = subprocess.check_output(
        [forest.rscript(), "--vanilla", "-e",
         'suppressPackageStartupMessages(library(grf)); '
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
        "parts": DEEP_PARTS if deep else BASELINE_PARTS,
        "execution": execution,
        "history": {"path": "Data/processed/controls.parquet", "rows": len(history)},
        "seed": SEED,
        "company_folds": config["validation_split"]["retrospective_group_folds"],
        "python": platform.python_version(),
        "python_packages": {pkg: version(pkg) for pkg in
                            ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "matplotlib")},
        "R_and_grf": version_r,
    }
    if deep:
        _, sources, _ = contracts(ROOT)
        manifest.update({
            "baseline_manifest": "results/empirical/run_manifest.json",
            "specification": "research_implementation.md#q33q35-深化研究的共同口径",
            "command": "python -X utf8 -B -m research.empirical.run_empirical "
                       "--part q33 --part q34 --part q35",
            "q33_validation": {"seed": import_module(".q33", __package__).SEED,
                               "holdout_fraction": 0.4, "unit": "firm"},
            "q33_founding_source": {"dataset_version": sources["quant"]["dataset_version"],
                                    "field": "stock_company.setup_date", "code_mapping": "bse_mapping"},
            "q34_validation": "deterministic firm and start-year fixed effects",
            "q35_validation": {"seed": SEED, "unit": "firm", "multipliers": 3999},
        })
    path = OUTPUT / ("q3_deep_manifest.json" if deep else "run_manifest.json")
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
