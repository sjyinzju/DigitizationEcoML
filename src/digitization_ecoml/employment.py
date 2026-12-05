import numpy as np
import pandas as pd

from .common import KEY, input_file, numeric, retain_eligible


def read_employment(raw, source, annual_suffix):
    frame = pd.read_excel(
        input_file(raw, source["file"]), sheet_name=source["sheet"],
        header=None, engine="openpyxl", dtype={0: "string"},
    )
    groups = {**source["education"], **source["occupation"]}
    mapping = {**source["id"], **groups, "_raw_bachelor_plus": source["bachelor_plus"]}
    mapping.update({f"_raw_{field}_share": [index + 1, "占比(%)"] for field, (index, _) in groups.items()})
    columns = {}
    for field, (index, header) in mapping.items():
        if header != frame.iat[0 if index < 2 else 1, index]:
            raise ValueError(f"就业工作簿第 {index + 1} 列的两级表头需要复核")
        columns[field] = frame.iloc[2:, index]
    result = pd.DataFrame(columns)
    report_date = pd.to_datetime(result.pop("_period"), errors="coerce")
    result["year"] = report_date.dt.year.where(report_date.dt.strftime("%m%d").eq(annual_suffix))
    return result


def reconcile_group(frame, names, label, divisor, tolerance, formal, audit):
    """Keep compatible parts of each disclosure and flag unresolved group conflicts."""
    total = frame.y_employees
    raw_counts = frame[names].apply(numeric)
    raw_shares = frame[[f"_raw_{name}_share" for name in names]].apply(numeric) / divisor
    raw_shares.columns = names
    counts = raw_counts.where(raw_counts.ge(0) & raw_counts.mod(1).eq(0))
    counts = counts.mask(counts.gt(total, axis=0))
    invalid_cell = raw_counts.notna() & counts.isna()

    other = names[-1]
    detailed = names[:-1]
    detailed_total = counts[detailed].sum(axis=1, min_count=1)
    ratio_from_count = counts.div(total.where(total.gt(0)), axis=0)
    differences = (ratio_from_count - raw_shares).abs().gt(tolerance)
    original_over = raw_counts.sum(axis=1, min_count=1).gt(total)
    explained_other = (
        original_over & raw_counts[other].notna() & detailed_total.le(total)
        & ~differences[detailed].any(axis=1) & ~invalid_cell[detailed].any(axis=1)
    )
    counts.loc[explained_other, other] = np.nan
    unresolved = counts.sum(axis=1, min_count=1).gt(total)
    counts = counts.mask(unresolved, axis=0)

    calculated = counts.div(total.where(total.gt(0)), axis=0)
    fallback = raw_shares.where(raw_counts.isna() & raw_shares.ge(0) & raw_shares.le(1))
    fallback = fallback.mask(unresolved | explained_other, axis=0)
    with_fallback = calculated.combine_first(fallback)
    share_over = with_fallback.sum(axis=1, min_count=1).gt(1 + tolerance * len(names))
    shares = with_fallback.mask(share_over, axis=0).combine_first(calculated)
    share_outside = (raw_shares.lt(0) | raw_shares.gt(1)).any(axis=1)
    conflict = unresolved | share_over | (invalid_cell.any(axis=1) & ~explained_other)
    any_information = counts.notna().any(axis=1) | shares.notna().any(axis=1)
    closed = counts.sum(axis=1, min_count=1).eq(total)
    recomputed = differences.any(axis=1) | share_outside
    status = np.select(
        [conflict, explained_other, ~any_information, ~closed, recomputed],
        ["conflict", "other_conflict", "unavailable", "partial", "recalculated"], default="ok",
    )
    frame[names] = counts
    frame[[name + "_share" for name in names]] = shares.to_numpy()
    frame[f"q_{label}"] = pd.Series(status, index=frame.index, dtype="string")

    audit[label] = {
        "原始已披露任一分类人数": int((formal & raw_counts.notna().any(axis=1)).sum()),
        "原始五类人数均有值": int((formal & raw_counts.notna().all(axis=1)).sum()),
        "原分类人数之和超过员工总数": int((formal & original_over).sum()),
        "原比例与人数重算相差超过0.005个百分点": int((formal & recomputed).sum()),
        "人数无效或超过总数": int((formal & invalid_cell.any(axis=1)).sum()),
        "清洗后人数合计闭合": int((formal & closed).sum()),
        "清洗后至少一项分类可用": int((formal & any_information).sum()),
        "清洗前后各份额": {
            name + "_share": [int(raw_shares.loc[formal, name].between(0, 1).sum()), int(shares.loc[formal, name].count())]
            for name in names
        },
    }
    return closed, conflict


def build_employment(raw, source, security, processing, audit):
    frame = read_employment(raw, source, processing["sample"]["annual_suffix"])
    frame = retain_eligible(frame, security, processing["sample"], audit, "就业")
    formal = frame.year.ge(processing["sample"]["first_year"])
    total = numeric(frame.y_employees)
    frame["y_employees"] = total.where(total.gt(0) & total.mod(1).eq(0))
    audit["就业"]["期间有效员工总数"] = int((formal & frame.y_employees.notna()).sum())
    tolerance = processing["employment"]["share_rounding_tolerance"]
    divisor = source["percent_divisor"]
    closed, conflict = reconcile_group(frame, list(source["education"]), "education", divisor, tolerance, formal, audit)
    reconcile_group(frame, list(source["occupation"]), "occupation", divisor, tolerance, formal, audit)

    raw_plus = numeric(frame._raw_bachelor_plus) / divisor
    tertiary = frame[["y_postgraduate_share", "y_bachelor_share"]]
    observed = tertiary.sum(axis=1, min_count=1)
    both = tertiary.sum(axis=1, min_count=2)
    fallback = raw_plus.where(
        closed & ~conflict & raw_plus.between(0, 1) & (raw_plus - observed).abs().le(tolerance)
    )
    frame["y_bachelor_plus_share"] = both.combine_first(fallback).where(lambda val: val.le(1))
    audit["education"].update({
        "有两项人数占比且原本科及以上比例不一致": int((formal & (raw_plus - both).abs().gt(tolerance)).sum()),
        "用闭合人数核验保留的原本科及以上比例": int((formal & both.isna() & fallback.notna()).sum()),
        "本科及以上占比清洗前后": [int((formal & raw_plus.between(0, 1)).sum()), int((formal & frame.y_bachelor_plus_share.notna()).sum())],
    })
    return frame[[*KEY, *[col for col in frame if col.startswith(("y_", "q_"))]]]
