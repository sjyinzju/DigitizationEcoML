"""Reproduce the public aggregate tables and figures from the local research panel."""

import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from digitization_ecoml.common import ROOT, contracts, require_unique
from digitization_ecoml.composite import CHANGE, COMPOSITE, DIMENSIONS, LAG, add_composite
from digitization_ecoml.modeling import modeling_config, modeling_inputs

from analysis import annual_trends, describe, explore, first_differences, prepare, sample_tables
from measurement import measurement_tables
from readiness import feasibility


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only", action="store_true", help="仅刷新汇总表")
    args = parser.parse_args()
    fields, _, processing = contracts()
    config = modeling_config()
    formal, history = modeling_inputs(ROOT / "Data")
    require_unique(formal, "正式研究面板")
    sample = processing["sample"]
    assert set(formal.year) == set(range(sample["first_year"], sample["last_year"] + 1))

    panel = prepare(add_composite(formal))
    columns = ["stock_code", "year", *DIMENSIONS, *DIMENSIONS.values(), COMPOSITE, LAG, CHANGE]
    panel[columns].to_parquet(ROOT / "Data/final/digital_composite.parquet", index=False)
    tech = processing["digital"]["technology_dimensions"]
    text_dimensions = processing["digital"]["text_dimensions"]
    changes = first_differences(panel)
    tables = sample_tables(panel)
    tables.update(measurement_tables(panel))
    tables["descriptive_statistics"] = describe(panel, fields.set_index("field"), tech, config["controls"]["core"])
    tables.update(annual_trends(panel, tech))
    tables.update(explore(panel, changes))
    tables.update(feasibility(panel, history, changes, config, tech, text_dimensions))

    output = ROOT / "results/descriptive"
    (output / "tables").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / "tables" / f"{name}.csv", index=False, encoding="utf-8-sig",
                     float_format="%.10g", lineterminator="\n")
    n_figures = 0
    if not args.tables_only:
        (output / "figures").mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="digitization-mpl-") as font_cache:
            os.environ["MPLCONFIGDIR"] = font_cache
            from figures import make_figures

            n_figures = make_figures(panel, tables, tech, output / "figures")
    questions = tables["question_samples"].question.nunique()
    print(f"D1–D5 完成。{len(formal):,} 条、{formal.stock_code.nunique():,} 家、{formal.shape[1]} 字段。"
          f"{questions} 个子问题，{len(tables)} 张汇总表，{n_figures} 张图。")


if __name__ == "__main__":
    main()
