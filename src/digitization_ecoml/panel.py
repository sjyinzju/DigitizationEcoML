from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd
from filelock import SoftFileLock

from .common import KEY, ROOT, contracts, require_unique, write_parquet
from .controls import QuantSnapshot, annual_identities, build_controls, load_security
from .digital import build_digital
from .employment import build_employment
from .features import add_features


def assemble(digital, employment, controls, fields, processing, audit):
    sample = processing["sample"]
    work = controls.merge(employment, on=KEY, how="left", validate="one_to_one", indicator="_employment_source")
    work = work.merge(digital, on=KEY, how="left", validate="one_to_one")
    work = pd.concat([work, add_features(work, processing["dynamic"], processing["dynamic_disclosures"])], axis=1)
    asset_conflict = work.x_digital_assets.gt(work.z_total_assets)
    work["q_digital_asset"] = work.q_digital_asset.mask(asset_conflict, "conflict")
    quality_cols = fields.loc[fields.group.eq("Quality"), "field"].tolist()
    work[quality_cols] = work[quality_cols].fillna("unavailable")

    in_period = work.year.between(sample["first_year"], sample["last_year"])
    outcome = fields.loc[fields.group.eq("Y") & fields.role.ne("动态"), "field"].tolist()
    has_y = work[outcome].notna().any(axis=1)
    measurement = pd.DataFrame({
        name: work[cols].notna().any(axis=1)
        for name, cols in processing["digital"]["valid_measurements"].items()
    })
    has_x = measurement.any(axis=1)
    observed_y = work._employment_source.eq("both")
    base = in_period & has_y
    mask = base & has_x
    audit["面板合并"] = {
        "期间有就业原行且符合上市资格": int((in_period & observed_y).sum()),
        "合资格但无有效就业": int((in_period & observed_y & ~has_y).sum()),
        "主研究全集（上市合资格且有有效就业）": int(base.sum()),
        "缺少三套有效数字化口径而排除": int((base & ~has_x).sum()),
        "因控制变量缺失而排除": 0,
        "跨源数字无形资产大于总资产": int((mask & asset_conflict).sum()),
    }
    output = work.loc[mask, fields.field.tolist()].sort_values(KEY).reset_index(drop=True)
    require_unique(output, "正式面板")
    measurement = measurement.loc[base].assign(year=work.loc[base, "year"]).reset_index(drop=True)
    return output, measurement


def build_panel(root=ROOT, raw_dir=None, quant_root=None, quant_project=None):
    from .modeling import modeling_config, modeling_smoke
    from .reporting import baseline_coverage, write_reports
    from .supplement import results
    from .validation import validate_dataset

    fields, sources, processing = contracts(root)
    data = root / "Data"
    raw = Path(raw_dir) if raw_dir else root / sources["raw_dir"]
    supplement = results(root / sources["quant"]["supplement"])
    baseline = baseline_coverage(root, processing["comparison"])
    with SoftFileLock(data / ".panel-build.lock", timeout=0), TemporaryDirectory(dir=data, prefix=".panel-build-") as tmp:
        stage = Path(tmp)
        for folder in ("processed", "final", "reports"):
            (stage / folder).mkdir()
        audit = {}
        with duckdb.connect(config={"threads": 6}) as connection:
            snapshot = QuantSnapshot(connection, sources["quant"], quant_root, quant_project)
            sample = processing["sample"]
            security = load_security(snapshot, sample, audit)
            digital = build_digital(raw, sources, security, processing, audit)
            digital_output = digital[[*KEY, *[col for col in digital if col.startswith(("x_", "q_"))],
                                      "z_report_chars", "_text_industry"]]
            write_parquet(digital_output, stage / "processed/digital.parquet", fields)
            print(f"数字化口径并集 {len(digital):,} 行（含历史）", flush=True)
            employment = build_employment(raw, sources["employment"], security, processing, audit)
            write_parquet(employment, stage / "processed/employment.parquet", fields)
            print(f"就业 {len(employment):,} 行（含历史）", flush=True)
            identities = annual_identities(raw, sources, sample, snapshot, security, digital, audit)
            controls = build_controls(snapshot, sources["quant"], sample, processing["financial"], security, identities, audit, supplement)
            write_parquet(controls, stage / "processed/controls.parquet", fields)
            print(f"上市资格及财务 {len(controls):,} 行（含历史）", flush=True)

        panel, measurement = assemble(digital_output, employment, controls, fields, processing, audit)
        final = Path("final/firm_year_panel.parquet")
        write_parquet(panel, stage / final, fields)
        fields.to_csv(stage / "final/data_dictionary.csv", encoding="utf-8-sig", index=False)
        checks = validate_dataset(stage, fields, sources, processing)
        checks["modeling"] = modeling_smoke(stage, modeling_config(root))
        write_reports(stage, panel, fields, sources, processing, audit, measurement, checks, snapshot.version, baseline, supplement)
        products = sorted(path.relative_to(stage) for path in stage.rglob("*") if path.is_file())
        products.remove(final)
        for product in [*products, final]:
            destination = data / product
            destination.parent.mkdir(parents=True, exist_ok=True)
            (stage / product).replace(destination)
    return checks
