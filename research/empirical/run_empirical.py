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
import pandas as pd

from digitization_ecoml.common import contracts
from digitization_ecoml.composite import CHANGE, COMPOSITE, DIMENSIONS
from digitization_ecoml.modeling import modeling_config, modeling_inputs
from . import forest, nonlinearity, q1, q2, q3
from .common import SEED, prepare


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data"
OUTPUT = ROOT / "results/empirical"
Q4_LOCAL = DATA / "auxiliary/q4"
FIRST_ROUND = "a859bb38d1bb41f233953f9644583f50c924767a"
BASELINE_PARTS = ("q1", "q2", "q3", "nonlinearity", "forest")
DEEP_PARTS = ("q33", "q34", "q35")
FOURTH_PARTS = ("q33_profiles", "q35_discovery", "q35_mediation")
Q4_PARTS = ("q41", "q42", "q43")


def set_plot_font():
    fonts = {item.name for item in fontManager.ttflist}
    chinese = next((font for font in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                                     "PingFang SC", "SimHei") if font in fonts), "sans-serif")
    plt.rcParams.update({"font.family": chinese, "axes.unicode_minus": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", action="append",
                        choices=(*BASELINE_PARTS, "q3_baseline", *DEEP_PARTS, *FOURTH_PARTS, *Q4_PARTS),
                        help="Repeat to select parts. Omit to run the complete study.")
    args = parser.parse_args()
    set_plot_font()
    parts = args.part or [*BASELINE_PARTS, *DEEP_PARTS, *FOURTH_PARTS, *Q4_PARTS]
    config = modeling_config(ROOT)
    raw = history = panel = None
    if set(parts) - {"q43"}:
        raw, history = modeling_inputs(DATA)
    if set(parts) - {"q42", "q43"}:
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
        elif part in Q4_PARTS:
            module = import_module(f".{part}", __package__)
            Q4_LOCAL.mkdir(parents=True, exist_ok=True)
            inputs = {"q41": (panel,), "q42": (DATA, raw, history, config), "q43": (config,)}[part]
            module.run(*inputs, tables, figures, Q4_LOCAL)
        elif part in (*DEEP_PARTS, *FOURTH_PARTS):
            module = import_module(f".{part}", __package__)
            source = (panel, history) if part.startswith("q35") else (panel,)
            module.run(*source, tables, figures)
        else:
            {"q1": q1, "q2": q2, "q3": q3}[part].run(panel, history, config, tables, figures)
    if not args.part:
        write_manifest(raw, history, config, panel)
    if all(part in parts for part in DEEP_PARTS):
        write_manifest(raw, history, config, panel, deep=True)
    if all(part in parts for part in FOURTH_PARTS):
        write_manifest(raw, history, config, panel, fourth=True)
    if "q43" in parts:
        write_q4_manifest(config)


def run_q3_baseline(panel, history, tables, figures):
    outcomes = q3.clean_outcomes(panel)
    q3.heterogeneity(outcomes, tables, figures)
    q3.dynamics(outcomes, tables, figures)
    q3.mechanisms(outcomes, history, tables, figures)
    forest.run(panel, tables, figures)


def write_manifest(panel, history, config, prepared, *, execution="single invocation", deep=False, fourth=False):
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
        "parts": FOURTH_PARTS if fourth else DEEP_PARTS if deep else BASELINE_PARTS,
        "execution": execution,
        "history": {"path": "Data/processed/controls.parquet", "rows": len(history)},
        "seed": SEED,
        "company_folds": config["validation_split"]["retrospective_group_folds"],
        "python": platform.python_version(),
        "python_packages": {pkg: version(pkg) for pkg in
                            ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "matplotlib")},
        "R_and_grf": version_r,
    }
    filename = "run_manifest.json"
    if deep or fourth:
        _, sources, _ = contracts(ROOT)
        manifest["q33_founding_source"] = {"dataset_version": sources["quant"]["dataset_version"],
                                           "field": "stock_company.setup_date", "code_mapping": "bse_mapping"}
    if deep:
        filename = "q3_deep_manifest.json"
        manifest.update({
            "baseline_manifest": "results/empirical/run_manifest.json",
            "specification": "research_implementation.md#q33q35-深化研究的共同口径",
            "command": "python -X utf8 -B -m research.empirical.run_empirical "
                       "--part q33 --part q34 --part q35",
            "q33_validation": {"seed": import_module(".q33", __package__).SEED,
                               "holdout_fraction": 0.4, "unit": "firm"},
            "q34_validation": "deterministic firm and start-year fixed effects",
            "q35_validation": {"seed": SEED, "unit": "firm", "multipliers": 3999},
        })
    if fourth:
        filename = "q3_fourth_manifest.json"
        discovery = import_module(".q35_discovery", __package__)
        manifest.update({
            "previous_manifest": "results/empirical/q3_deep_manifest.json",
            "specification": "research_implementation.md#第四轮企业画像与机制发现",
            "command": "python -X utf8 -B -m research.empirical.run_empirical "
                       "--part q33_profiles --part q35_discovery --part q35_mediation",
            "q33_profiles_validation": {"seed": import_module(".q33", __package__).SEED,
                                        "holdout_fraction": 0.4, "unit": "firm"},
            "q35_discovery_validation": {"split_seed": discovery.SPLIT_SEED, "forest_seed": SEED,
                                          "holdout_fraction": discovery.HOLDOUT_SHARE,
                                          "training_folds": manifest["company_folds"], "unit": "firm"},
            "q35_mediation_validation": {"split": "same as q35_discovery", "forest_seeds": [42, 43, 44, 45],
                                          "draws_from_mediator_distribution": 48,
                                          "inference": "firm-clustered conditional on fitted forests"},
        })
    path = OUTPUT / filename
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_q4_manifest(config):
    from . import q33, q41, q42, q43

    original = json.loads((OUTPUT / "q3_fourth_manifest.json").read_text(encoding="utf-8"))
    tables = OUTPUT / "tables"
    reference = pd.read_csv(tables / "q4_2_reference.csv").groupby("fit_date").n_obs.sum()
    selection = pd.read_csv(tables / "q4_2_selected.csv")
    thresholds = pd.read_csv(tables / "q4_1_thresholds.csv")
    _, sources, _ = contracts(ROOT)
    manifest = {
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "design": "research_design_q4.md",
        "previous_manifest": "results/empirical/q3_fourth_manifest.json",
        "command": "python -X utf8 -B -m research.empirical.run_empirical --part q41 --part q42 --part q43",
        "parts": Q4_PARTS,
        "panel": original["panel"],
        "processed_inputs": [f"Data/processed/{name}.parquet" for name in ("controls", "employment", "digital")],
        "quant_dataset_version_for_panel": sources["quant"]["dataset_version"],
        "python": platform.python_version(),
        "python_packages": {pkg: version(pkg) for pkg in
                            ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "matplotlib")},
        "response_forest": {
            "firm_holdout_fraction": .4, "seed": q33.SEED, "minimum_firms": q33.MIN_FIRMS,
            "thresholds": thresholds[["outcome", "median_per_10", "direction", "founding_source"]].to_dict("records"),
            "overlap": "intersection of held-out group P05–P95 predicted treatment, train OOB variance P01",
        },
        "forecast": {
            **config["q4_forecast"], "seed": SEED,
            "training_target_through": config["validation_split"]["train_through"],
            "validation_year": config["validation_split"]["validation_through"],
            "test_years": list(range(config["validation_split"]["validation_through"] + 1,
                                     config["q4_forecast"]["last_target_year"] + 1)),
            "frozen_on": selection.freeze_on.iloc[0],
            "digital_reference_rows_by_fit_date": {date[:10]: int(n) for date, n in reference.items()},
            "primary_metrics": ["average_precision", "RMSE"],
            "other_metrics": ["ROC-AUC", "Brier", "calibration", "MAE", "R2", "R2 vs zero change"],
            "selected_models": selection[["task", "learner", "block"]].to_dict("records"),
        },
        "allocation": {"quotas": q43.QUOTAS, "primary_quota": q43.MAIN_QUOTA, "count_rounding": "floor",
                       "ties": "stock_code ascending", "resampling_unit": "firm",
                       "risk_metrics": q43.RISK_METRICS},
        "local_outputs": [str((Q4_LOCAL / name).relative_to(ROOT).as_posix())
                          for name in (q41.HOLDOUT_FILE, q41.OOB_FILE, q42.PREDICTION_FILE)],
        "public_outputs": sorted(path.relative_to(ROOT).as_posix() for pattern in ("tables/q4_*.csv", "figures/q4_*.png")
                                 for path in OUTPUT.glob(pattern)),
    }
    (OUTPUT / "q4_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
