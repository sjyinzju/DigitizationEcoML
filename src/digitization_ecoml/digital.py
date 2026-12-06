import numpy as np
import pandas as pd

from .common import (
    KEY, archive_member, as_string, industry_codes, numeric, province_codes, read_stata,
    retain_eligible, safe_ratio, stock_codes,
)


def technology(raw, source, security, processing, audit):
    frame = pd.read_excel(archive_member(raw, source), sheet_name=source["sheet"], engine="openpyxl")
    frame = frame[list(source["columns"].values())].rename(
        columns={header: field for field, header in source["columns"].items()}
    )
    dims = processing["digital"]["technology_dimensions"]
    flags = [*dims, "x_digital_broad", "_digitech"]
    for column in flags:
        frame[column] = numeric(frame[column])
    complete = frame[[*dims, "_digitech"]].isin([0, 1]).all(axis=1)
    expected = frame[dims].eq(1).any(axis=1).astype(int)
    equivalent = frame.loc[complete, "_digitech"].eq(expected.loc[complete])
    if not equivalent.all():
        raise ValueError("DigiTech 与六项技术的任一采用标记出现差异，请复核供应方口径")
    audit["DigiTech"] = {
        "全源可比较行": int(complete.sum()),
        "全源原始行": len(frame),
        "与六项任一采用的差异": int((~equivalent).sum()),
    }
    frame = retain_eligible(frame, security, processing["sample"], audit, "技术采用")
    for column in flags:
        frame[column] = frame[column].where(frame[column].isin([0, 1]))
    frame["x_tech_breadth"] = frame[dims].sum(axis=1, min_count=len(dims))
    return frame.drop(columns="_digitech")


def text_measure(raw, source, security, processing, audit):
    config = processing["digital"]
    frequency_columns = {f"_{col}_freq": raw_name for col, raw_name in source["frequencies"].items()}
    columns = {**source["columns"], **frequency_columns}
    frame = retain_eligible(read_stata(raw, source, columns), security, processing["sample"], audit, "年报文本")
    formal = frame.year.ge(processing["sample"]["first_year"])
    dims = config["text_dimensions"]
    chars = numeric(frame.z_report_chars)
    frame["z_report_chars"] = chars.where(chars.ge(config["minimum_report_chars"]) & chars.mod(1).eq(0))
    audit["年报文本"]["过短或无字符数"] = int((formal & frame.z_report_chars.isna()).sum())
    correction = pd.Series(False, index=frame.index)
    for field in dims:
        value = numeric(frame[field])
        frequency = numeric(frame[f"_{field}_freq"])
        valid_frequency = frequency.where(frequency.ge(0) & frequency.mod(1).eq(0))
        checked = safe_ratio(valid_frequency, frame.z_report_chars)
        disagree = (value - checked).abs().gt(config["ratio_tolerance"])
        correction |= disagree
        value = value.where(value.between(0, 1) & ~disagree).combine_first(checked)
        frame[field] = value.where(value.between(0, 1) & frame.z_report_chars.notna())
    audit["年报文本"]["原词频比例与公式不一致行"] = int((formal & correction).sum())
    index = numeric(frame.x_dt_zhao)
    frame["x_dt_zhao"] = index.where(index.between(0, 1 + config["ratio_tolerance"]) & chars.ge(config["minimum_report_chars"]))
    frame["x_text_intensity"] = frame[dims].sum(axis=1, min_count=len(dims))
    proportions = frame[dims].div(frame.x_text_intensity.where(frame.x_text_intensity.gt(0)), axis=0)
    entropy = -proportions.mul(np.log(proportions.where(proportions.gt(0)))).sum(axis=1) / np.log(len(dims))
    frame["x_text_diversity"] = entropy.clip(0, 1).where(frame.x_text_intensity.gt(0))
    frame["_text_industry"] = industry_codes(frame._text_industry)
    frame["_text_province"] = province_codes(frame._text_province)
    frame["_text_name"] = as_string(frame._text_name)
    industry = frame.groupby(["year", "_text_industry"]).x_text_intensity
    frame["x_industry_percentile"] = safe_ratio(industry.rank(method="average") - 1, industry.transform("count") - 1)
    audit["年报文本"]["正式期有效文本零词频"] = int((formal & frame.x_text_intensity.eq(0)).sum())
    return frame.drop(columns=[*frequency_columns, "_source_freq_total"])


def asset_measure(raw, source, security, processing, audit):
    frame = retain_eligible(read_stata(raw, source), security, processing["sample"], audit, "数字无形资产")
    formal = frame.year.ge(processing["sample"]["first_year"])
    digital, total = (numeric(frame[c]) * source["amount_multiplier"] for c in ("x_digital_assets", "x_intangible_assets"))
    conflict = digital.lt(0) | total.lt(0) | digital.gt(total)
    frame["x_digital_assets"] = digital.where(digital.ge(0) & ~digital.gt(total))
    frame["x_intangible_assets"] = total.where(total.ge(0))
    frame["x_digital_asset_share"] = safe_ratio(frame.x_digital_assets, frame.x_intangible_assets)
    raw_share = numeric(frame.pop("_asset_share"))
    differs = (frame.x_digital_asset_share - raw_share).abs().gt(processing["digital"]["ratio_tolerance"])
    status = np.select(
        [conflict, differs, frame.x_digital_asset_share.notna(), total.eq(0)],
        ["conflict", "recalculated", "ok", "no_denominator"], default="unavailable",
    )
    frame["q_digital_asset"] = pd.Series(status, index=frame.index, dtype="string")
    frame["_asset_name"] = as_string(frame._asset_name)
    frame["_asset_industry"] = industry_codes(frame._asset_industry)
    frame["_asset_province"] = province_codes(frame._asset_province)
    audit["数字无形资产"].update({
        "期间原比例有效行": int((formal & raw_share.between(0, 1)).sum()),
        "期间金额冲突行": int((formal & conflict).sum()),
        "期间重算差异行": int((formal & differs).sum()),
        "期间清洗后比例有效行": int((formal & frame.x_digital_asset_share.notna()).sum()),
    })
    details = read_stata(raw, {**source, "member": source["detail_member"]}, source["detail_columns"])
    details["stock_code"] = stock_codes(details.stock_code).replace(security.bare_aliases)
    keys = security.years.loc[security.years.year.ge(processing["sample"]["first_year"]), KEY]
    details = details.merge(keys, on=KEY, validate="many_to_one").drop_duplicates()
    sums = details.groupby(KEY).agg(
        detail_lines=("_detail_amount", "size"), usable_lines=("_detail_amount", "count"),
        detail_amount=("_detail_amount", "sum"), detail_total=("_detail_total", "max"),
        totals=("_detail_total", "nunique"),
    ).reset_index()
    paired = sums.merge(frame[[*KEY, "x_digital_assets", "x_intangible_assets"]], on=KEY, how="left", indicator=True)
    factor = source["amount_multiplier"]
    same_base = (paired.detail_total * factor - paired.x_intangible_assets).abs().le(1)
    complete_detail = paired.detail_lines.eq(paired.usable_lines) & paired.totals.eq(1)
    same_amount = (paired.detail_amount * factor - paired.x_digital_assets).abs().le(1)
    audit["资产明细核对"] = {
        "正式期有效明细项": len(details),
        "正式期明细企业年": len(sums),
        "仅见明细但未见供应方汇总的企业年": int(paired._merge.ne("both").sum()),
        "明细完整且与汇总分母一致": int((complete_detail & same_base).sum()),
        "其中明细合计与汇总金额也一致": int((complete_detail & same_base & same_amount).sum()),
    }
    return frame


def build_digital(raw, sources, security, processing, audit):
    tech = technology(raw, sources["technology"], security, processing, audit)
    text = text_measure(raw, sources["text"], security, processing, audit)
    asset = asset_measure(raw, sources["assets"], security, processing, audit)
    digital = tech.merge(text, on=KEY, how="outer", validate="one_to_one")
    digital = digital.merge(asset, on=KEY, how="outer", validate="one_to_one")
    formal = digital.year.ge(processing["sample"]["first_year"])
    for label, columns in processing["digital"]["valid_measurements"].items():
        audit[label]["期间清洗后有效测量行"] = int((formal & digital[columns].notna().any(axis=1)).sum())
    return digital.sort_values(KEY).reset_index(drop=True)
