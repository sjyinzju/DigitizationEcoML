"""Q3.3. Compare adjacent-year employment responses by pre-period firm type."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from digitization_ecoml.common import contracts
from digitization_ecoml.controls import access_dates, quant_manifest
from research.descriptive.analysis import EDUCATION, OCCUPATION, SECTORS

from . import forest
from .common import KEY, _interval, align, complete, linear_model, sample_info
from .q3 import GROWTH, LABELS, LAG_CORE, SHARES, TWFE, adjust_fdr, annual_tercile, save_plot


PRIMARY = [GROWTH, *SHARES]
SEED = 73
MIN_FIRMS = 50
TREATMENT = "delta_D"
OUTCOME_LABEL = {**LABELS, GROWTH: "年度净就业增长"}
TYPE_FIELDS = {
    "size": ("资产规模", "总资产的自然对数"),
    "capital": ("资本密集度", "期末固定资产 / 期末总资产"),
    "labor": ("劳动密集度", "期末员工数 / 期末总资产（每亿元）"),
    "rd": ("研发密集度", "研发投入合计 / 营业收入"),
    "skill": ("技能密集度", "本科及以上员工数 / 员工总数，沿用有效披露占比"),
    "listing": ("上市年限", "处理前财年减上市年份"),
    "founding": ("企业年龄", "处理前财年减 QuantData stock_company.setup_date 成立年份"),
    "growth": ("前期成长性", "相邻年合并营业收入同比增速"),
    "digital": ("初始数字化水平", "既有三维等权综合指数 D"),
}
DETAIL_INDUSTRIES = {
    "C27": "医药制造业", "C39": "计算机、通信和其他电子设备制造业",
    "C40": "仪器仪表制造业", "I65": "软件和信息技术服务业",
}
UNAVAILABLE = {
    "hightech_manufacturing": ("官方高技术制造业", "供应商行业只到大类，部分高技术活动需要行业中类、小类或业务明细"),
    "hightech_service": ("官方高技术服务业", "统计局定义需要行业小类及部分活动明细，可识别 I、M、I65 行业"),
    "certified_hightech": ("正式认定高新技术企业", "项目原始表及已用证券资料无企业代码、认定和有效年份的对应记录"),
}
SECONDARY = [f"{name}_share" for name in [*EDUCATION, *OCCUPATION] if f"{name}_share" not in SHARES]
SECONDARY += [f"log1p_{name}" for name in ["y_bachelor_plus", *EDUCATION, *OCCUPATION]]


def founding_years():
    _, sources, _ = contracts()
    _, paths = quant_manifest(sources["quant"])
    dates = pd.concat([pd.read_parquet(path, columns=["ts_code", "setup_date"])
                       for path in paths["stock_company"]], ignore_index=True)
    mapped = pd.concat([pd.read_parquet(path, columns=["o_code", "n_code"])
                        for path in paths["bse_mapping"]], ignore_index=True).drop_duplicates()
    mapped = mapped.loc[mapped.n_code.str.fullmatch(r"[0-9]{6}\.BJ")
                        & mapped.o_code.str.fullmatch(r"[0-9]{6}\.BJ")]
    old_codes = mapped.drop_duplicates("n_code", keep=False).set_index("n_code").o_code
    dates["stock_code"] = dates.ts_code.replace(old_codes.to_dict()).str[:6]
    dates["setup_date"] = access_dates(dates.setup_date)
    return (dates.dropna(subset=["setup_date"])[["stock_code", "setup_date"]]
            .drop_duplicates().drop_duplicates("stock_code", keep=False))


def prepare(panel, *, founding=None):
    if founding is None:
        founding = founding_years()
    frame = panel.merge(founding, on="stock_code", how="left", validate="many_to_one")
    founded = frame.setup_date.where(frame.setup_date.le(pd.to_datetime(frame.list_date)))
    valid_skill = frame.y_bachelor_plus_share.where(frame.q_education.ne("conflict"))
    frame = frame.assign(size=frame.z_size, capital=frame.z_capital_intensity,
                         labor=1e8 * frame.y_employees / frame.z_total_assets.where(frame.z_total_assets.gt(0)),
                         rd=frame.z_rd_investment_intensity, skill=valid_skill,
                         listing=frame.year - pd.to_datetime(frame.list_date).dt.year,
                         founding=frame.year - founded.dt.year, growth=frame.z_growth,
                         digital=frame.D, industry=frame.z_industry)
    for family, names in [("education", EDUCATION), ("occupation", OCCUPATION)]:
        valid = frame[f"q_{family}"].ne("conflict")
        closed = valid & frame[names].sum(axis=1, min_count=len(names)).eq(frame.y_employees)
        for name in names:
            share = f"{name}_share"
            frame[share] = frame[share].where(valid if share in PRIMARY else closed)
            frame[f"log1p_{name}"] = np.log1p(frame[name].where(closed).astype(float))
        if family == "education":
            frame[SHARES[0]] = valid_skill
            count = frame[["y_bachelor", "y_postgraduate"]].sum(axis=1, min_count=2)
            frame["log1p_y_bachelor_plus"] = np.log1p(count.where(closed).astype(float))
    # Rank against all baseline firm-years before requiring a treatment pair or outcome.
    for field in TYPE_FIELDS:
        values = frame[field].astype(float).replace([np.inf, -np.inf], np.nan)
        frame[field] = values
        frame[f"group_{field}"] = annual_tercile(values, frame.year)
        frame[f"rank_{field}"] = values.groupby(frame.year).rank(method="average", pct=True)
    columns = ["D", "E", *SHARES, *SECONDARY, "industry", *TYPE_FIELDS,
               *(f"{kind}_{field}" for field in TYPE_FIELDS for kind in ("group", "rank"))]
    data = align(frame, columns, 1, "prior_")
    data = align(data, ["industry", *(f"group_{field}" for field in TYPE_FIELDS)], 2, "earlier_")
    data[TREATMENT] = data.D - data.prior_D
    data[f"change_{GROWTH}"] = data.E - data.prior_E
    data[f"prior_{GROWTH}"] = data.prior_E
    for outcome in [*SHARES, *SECONDARY]:
        data[f"change_{outcome}"] = data[outcome] - data[f"prior_{outcome}"]
    for outcome in PRIMARY:
        data[f"prior_square_{outcome}"] = data[f"prior_{outcome}"] ** 2
    return data


def types(frame, period):
    code = frame[f"{period}_industry"]
    sector = code.str[0]
    for field, (label, definition) in TYPE_FIELDS.items():
        ref, target = ("high", "low") if field in ("size", "digital") else ("low", "high")
        groups = frame[f"{period}_group_{field}"]
        yield field, label, definition, groups, ref, target
    for field, label in SECTORS.items():
        if field != "C":
            yield field, label, "基期中上协行业代码门类", sector, "C", field
    for field, label in DETAIL_INDUSTRIES.items():
        groups = sector.where(sector.eq("C")).mask(code.eq(field), field)
        name = "相同行业门类的其他制造业" if field.startswith("C") else "制造业"
        yield field, label, f"基期中上协行业大类，和{name}比较", groups, "C", field


def effect(row, outcome):
    scale = 1000  # 10 points of ΔD and 100× share or log difference.
    unit = "就业对数增长×100" if outcome == GROWTH else (
        "log(1+分类人数)变化×100" if outcome.startswith("log1p_") else "百分点")
    threshold = 0.5 if unit == "百分点" else 1.0
    scaled = {name: scale * row.get(name, np.nan) for name in ("estimate", "se", "ci_low", "ci_high")}
    return dict(row, **{f"{name}_per_10": value for name, value in scaled.items()}, unit=unit,
                large_difference_threshold=threshold,
                excludes_large_absolute_difference=(scaled["ci_low"] > -threshold
                                                     and scaled["ci_high"] < threshold))


def metadata(outcome, field, label, definition, ref, target, period, method):
    return dict(outcome=outcome, type_id=field, type_label=label, definition=definition,
                baseline="t-2" if period == "earlier" else "t-1", reference=ref, target=target,
                treatment=TREATMENT, method=method, family="primary" if outcome in PRIMARY else "secondary")


def fe_pair(data, response, controls, ref, target):
    data = data.loc[data.stock_code.duplicated(keep=False)].copy()
    data["group_flag"] = data.group.eq(target).astype(float)
    if min(data.groupby("group").stock_code.nunique().reindex([ref, target], fill_value=0)) < MIN_FIRMS:
        return {}, data
    data["group_target"] = data[TREATMENT] * data.group_flag
    data["group_reference"] = data[TREATMENT] * (1 - data.group_flag)
    slopes, covariance = linear_model(data, response, ["group_reference", "group_target"],
                                      [*controls, "group_flag"], TWFE)
    if any(row["status"] != "ok" for row in slopes):
        return {}, data
    reference, focal = slopes
    difference = focal["estimate"] - reference["estimate"]
    se = np.sqrt(max(0, covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1]))
    lo, hi, p = _interval(difference, se, focal["n_firms"])
    contrast = dict(focal, term="target_minus_reference", estimate=difference,
                    se=se, ci_low=lo, ci_high=hi, p_value=p)
    return {"reference": reference, "target": focal, "difference": contrast}, data


def group_coverage(group, used, variable, raw, ref, target, meta, lo, hi):
    ranks = variable.dropna()
    observed = group[TREATMENT].dropna()
    return dict(meta, group=raw, comparison_member=raw in (ref, target),
                **sample_info(group), used_n_obs=len(used), used_n_firms=used.stock_code.nunique(),
                baseline_year_min=group.year.min() - (2 if meta["baseline"] == "t-2" else 1),
                baseline_year_max=group.year.max() - (2 if meta["baseline"] == "t-2" else 1),
                baseline_value_min=ranks.min(), baseline_value_max=ranks.max(),
                observed_delta_p05=observed.quantile(.05), observed_delta_p95=observed.quantile(.95),
                common_low=lo, common_high=hi)


def write_aggregates(frame, path, *, raw_columns=(), overlap_columns=()):
    result = frame.copy()
    sparse = result.n_firms.lt(5)
    columns = [*raw_columns, *(column for column in ["sample_hash"] if column in result)]
    result.loc[sparse, columns] = np.nan
    if overlap_columns:
        compared = result.group.eq(result.reference) | result.group.eq(result.target)
        omit = result.assign(suppress=sparse & compared).groupby(["outcome", "type_id", "method"]).suppress.transform("any")
        result.loc[omit, list(overlap_columns)] = np.nan
    result.to_csv(path, index=False)


def fe_tables(data, tables):
    estimates, coverage, continuous = [], [], []
    for outcome in [*PRIMARY, *SECONDARY]:
        print(f"Q3.3 fixed effects: {outcome}", flush=True)
        response = f"change_{outcome}"
        controls = [*LAG_CORE, "prior_D", f"prior_{outcome}"]
        if outcome in PRIMARY:
            controls.append(f"prior_square_{outcome}")
        work = complete(data, [response, TREATMENT, *controls])
        for period in (["prior", "earlier"] if outcome in PRIMARY else ["prior"]):
            for field, label, definition, groups, ref, target in types(work, period):
                if outcome in SECONDARY and period == "prior" and field not in [*TYPE_FIELDS, "I", "M", *DETAIL_INDUSTRIES]:
                    continue
                method = "fe_common_support" if period == "prior" else "fe_earlier_baseline"
                meta = metadata(outcome, field, label, definition, ref, target, period, method)
                assigned = work.assign(group=groups)
                pair = assigned.loc[assigned.group.isin([ref, target])]
                q = (pair.groupby("group")[TREATMENT].quantile([.05, .95]).unstack()
                     .reindex(index=[ref, target], columns=[.05, .95]))
                lo, hi = q.iloc[:, 0].max(skipna=False), q.iloc[:, 1].min(skipna=False)
                fit, used = fe_pair(pair.loc[pair[TREATMENT].between(lo, hi)], response, controls, ref, target)
                if fit:
                    estimates.extend(dict(meta, component=term, **effect(row, outcome)) for term, row in fit.items())
                else:
                    estimates.append(dict(meta, component="difference", status="insufficient_overlap_or_variation",
                                          **effect(sample_info(used), outcome)))
                coverage_groups = [ref, target] + (["middle"] if field in TYPE_FIELDS else [])
                coverage_groups += ["missing"] if field in TYPE_FIELDS else []
                for name in coverage_groups:
                    group = assigned.loc[assigned.group.isna() if name == "missing" else assigned.group.eq(name)]
                    baseline = group[f"prior_{field}"] if period == "prior" and field in TYPE_FIELDS else pd.Series(dtype=float)
                    actual = used.loc[used.group.eq(name)] if name in (ref, target) else used.iloc[:0]
                    coverage.append(dict(group_coverage(group, actual, baseline, name, ref, target, meta, lo, hi),
                                         status="ok" if fit else "insufficient_overlap_or_variation"))
        if outcome in PRIMARY:
            for field, (label, definition) in TYPE_FIELDS.items():
                rank = f"prior_rank_{field}"
                sample = complete(work, [rank])
                sample["rank_interaction"] = sample[TREATMENT] * (sample[rank] - .5)
                row = linear_model(sample, response, "rank_interaction", [*controls, TREATMENT, rank], TWFE)[0][0]
                meta = metadata(outcome, field, label, definition, "rank_0", "rank_1", "prior", "fe_continuous_rank")
                continuous.append(dict(meta, component="difference", **effect(row, outcome)))
    output = pd.DataFrame([*estimates, *continuous])
    selection = output.component.eq("difference")
    output["q_value"] = np.nan
    output.loc[selection, "q_value"] = adjust_fdr(output.loc[selection].copy(), ["family", "method"]).q_value
    write_aggregates(output, tables / "q3_3_type_differences.csv")
    write_aggregates(pd.DataFrame(coverage), tables / "q3_3_type_support.csv",
                     raw_columns=("baseline_value_min", "baseline_value_max", "observed_delta_p05", "observed_delta_p95"),
                     overlap_columns=("common_low", "common_high"))
    return output


def forest_holdout(data):
    _, holdout_idx = next(GroupShuffleSplit(n_splits=1, test_size=.4, random_state=SEED)
                          .split(data, groups=data.stock_code))
    return set(data.iloc[holdout_idx].stock_code)


def forest_sample(data, outcome, heldout, extras):
    controls = [*LAG_CORE, "prior_D", f"prior_{outcome}"]
    work = complete(data, [f"change_{outcome}", TREATMENT, *controls])
    extra = [name for name in dict.fromkeys(extras) if name not in controls]
    flags = [f"missing_{name}" for name in extra]
    for name, missing in zip(extra, flags):
        work[missing] = work[name].isna().astype(int)
        work[name] = work[name].fillna(0)
    test = np.flatnonzero(work.stock_code.isin(heldout).to_numpy())
    return work, test, [*controls, *extra, *flags]


def forest_tables(data, tables):
    estimates, coverage, diagnostics, calibrations = [], [], [], []
    heldout = forest_holdout(data)
    for outcome in PRIMARY:
        extras = [f"prior_{field}" for field in ("labor", "rd", "skill", "founding")]
        work, test, features = forest_sample(data, outcome, heldout, extras)
        print(f"Q3.3 honest forest: {outcome}, {len(work):,} firm-years", flush=True)
        _, predictions, cal = forest._train(work, outcome, features,
                                            treatment=TREATMENT, test=test, seed=SEED)
        sample = pd.concat([work.iloc[test].reset_index(drop=True), predictions], axis=1)
        training = work.loc[~work.stock_code.isin(heldout)]
        for cohort, rows in (("training_cluster_oob", training), ("heldout_firms", sample)):
            record = cal.loc[cal["sample"].eq(cohort)].assign(outcome=outcome, **sample_info(rows))
            g = record.n_firms.iloc[0]
            intervals = [_interval(item.estimate, item.se, g)[:2] for item in record.itertuples()]
            record[["ci_low", "ci_high"]] = np.asarray(intervals)
            calibrations.append(record)
        floor = sample.train_variance_floor.iloc[0]
        train_low, train_high = sample.train_low.iloc[0], sample.train_high.iloc[0]
        region = np.select([sample.prediction.le(train_low), sample.prediction.ge(train_high)], ["low", "high"], "middle")
        subgroup = ("predicted", "森林预测反应", "由训练企业袋外斜率的三分点划分", region, "low", "high")
        diagnostics.append(dict(outcome=outcome, seed=SEED, **sample_info(sample),
                                overlap_with_training_firms=len(set(training.stock_code) & set(sample.stock_code)),
                                train_n_firms=training.stock_code.nunique(), train_n_obs=len(training),
                                train_delta_variance_floor=floor, train_slope_cut_low=train_low,
                                train_slope_cut_high=train_high, residual_delta_sd=(sample[TREATMENT] - sample.d_hat).std(),
                                weight_abs_p99=sample.weight.abs().quantile(.99)))
        for field, label, definition, groups, ref, target in [subgroup, *types(sample, "prior")]:
            meta = metadata(outcome, field, label, definition, ref, target, "prior",
                            "heldout_predicted_response" if field == "predicted" else "heldout_firm_type")
            cut = sample.assign(group=groups).loc[lambda x: x.group.isin([ref, target])]
            q = (cut.groupby("group").d_hat.quantile([.05, .95]).unstack()
                 .reindex(index=[ref, target], columns=[.05, .95]))
            lo, hi = q.iloc[:, 0].max(skipna=False), q.iloc[:, 1].min(skipna=False)
            restricted = cut.loc[cut.d_hat.between(lo, hi) & cut.variance.ge(floor)]
            for group in (ref, target):
                before, after = cut.loc[cut.group.eq(group)], restricted.loc[restricted.group.eq(group)]
                coverage.append(dict(meta, group=group, **sample_info(before), used_n_obs=len(after),
                                     used_n_firms=after.stock_code.nunique(), predicted_support_low=lo,
                                     predicted_support_high=hi, variance_floor=floor,
                                     observed_delta_p05=before[TREATMENT].quantile(.05),
                                     observed_delta_p95=before[TREATMENT].quantile(.95)))
            if min(restricted.groupby("group").stock_code.nunique().reindex([ref, target], fill_value=0)) < MIN_FIRMS:
                estimates.append(dict(meta, component="difference", status="fewer_than_50_firms_per_group",
                                      **effect(sample_info(restricted), outcome)))
                continue
            for term, row in zip(("reference", "target", "difference"), forest._score_contrast(restricted, ref, target)):
                estimates.append(dict(meta, component=term, status="ok", **effect(row, outcome)))
    output = pd.DataFrame(estimates)
    select = output.component.eq("difference")
    output["q_value"] = np.nan
    output.loc[select, "q_value"] = adjust_fdr(output.loc[select].copy(), ["method"]).q_value
    write_aggregates(output, tables / "q3_3_type_forest.csv")
    write_aggregates(pd.DataFrame(coverage), tables / "q3_3_type_forest_support.csv",
                     raw_columns=("observed_delta_p05", "observed_delta_p95"),
                     overlap_columns=("predicted_support_low", "predicted_support_high"))
    pd.DataFrame(diagnostics).to_csv(tables / "q3_3_type_forest_diagnostics.csv", index=False)
    calibration = pd.concat(calibrations, ignore_index=True)
    calibration["p_value"] = calibration.p_value_one_sided
    (adjust_fdr(calibration, ["sample", "term"]).drop(columns="p_value")
     .rename(columns={"q_value": "q_value_one_sided"})
     .to_csv(tables / "q3_3_type_forest_calibration.csv", index=False))
    return output


def availability(data, tables):
    rows = []
    for field, (label, explanation) in UNAVAILABLE.items():
        rows.append(dict(type_id=field, type_label=label, definition=explanation,
                         n_obs=0, n_firms=0, status="unavailable"))
    for field, (label, definition) in TYPE_FIELDS.items():
        for year, frame in data.groupby("year"):
            valid = frame.loc[frame[field].notna()]
            for group in ("low", "middle", "high", "missing"):
                field_group = frame[f"group_{field}"]
                sub = frame.loc[field_group.isna() if group == "missing" else field_group.eq(group)]
                rows.append(dict(type_id=field, type_label=label, definition=definition,
                                 measurement_year=year, group=group, **sample_info(sub),
                                 n_firms_in_year=frame.stock_code.nunique(), n_firms_classified=valid.stock_code.nunique(),
                                 value_min=sub[field].min(), value_max=sub[field].max(), status="available"))
    code = data.industry
    for field, label in {**SECTORS, **DETAIL_INDUSTRIES}.items():
        selected = code.str[0].eq(field) if len(field) == 1 else code.eq(field)
        for year, sub in data.loc[selected].groupby("year"):
            rows.append(dict(type_id=field, type_label=label, definition="中上协行业代码",
                             measurement_year=year, **sample_info(sub), status="available"))
    write_aggregates(pd.DataFrame(rows), tables / "q3_3_type_availability.csv",
                     raw_columns=("value_min", "value_max"))


def comparison_table(fe, validation, tables):
    """One row per principal type and outcome, with group counts and both slopes."""
    keys = ["outcome", "type_id"]
    spec = fe.loc[fe.method.eq("fe_common_support") & fe.family.eq("primary")]
    meta = [*keys, "type_label", "definition", "baseline", "reference", "target", "unit", "status",
            "year_min", "year_max", "n_obs", "n_firms", "large_difference_threshold", "excludes_large_absolute_difference"]
    slopes = ["estimate_per_10", "ci_low_per_10", "ci_high_per_10"]
    contrasts = spec.loc[spec.component.eq("difference"), [*meta, *slopes, "q_value"]]
    result = contrasts.rename(columns={column: f"difference_{column}" for column in [*slopes, "q_value"]})
    for role in ("reference", "target"):
        items = spec.loc[spec.component.eq(role), [*keys, *slopes]]
        result = result.merge(items.rename(columns={c: f"{role}_{c}" for c in slopes}), on=keys, how="left")
    support = pd.read_csv(tables / "q3_3_type_support.csv")
    support = support.loc[support.method.eq("fe_common_support") & support.family.eq("primary")]
    for role in ("reference", "target"):
        items = support.loc[support.group.eq(support[role]), [*keys, "used_n_obs", "used_n_firms"]]
        result = result.merge(items.rename(columns={f"used_n_{c}": f"{role}_n_{c}" for c in ["obs", "firms"]}),
                              on=keys, how="left")
    check = validation.loc[validation.method.eq("heldout_firm_type") & validation.component.eq("difference"),
                           [*keys, *slopes, "q_value", "n_obs", "n_firms", "status"]]
    result = result.merge(check.rename(columns={c: f"heldout_{c}" for c in check if c not in keys}), on=keys, how="left")
    result["same_direction_bh_both"] = ((result.difference_estimate_per_10 * result.heldout_estimate_per_10).gt(0)
                                        & result.difference_q_value.lt(.05) & result.heldout_q_value.lt(.05))
    result.to_csv(tables / "q3_3_type_comparison.csv", index=False)


def plot(fe, validation, figures):
    ids = [*TYPE_FIELDS, "I", "M", "I65", "C27", "C39", "C40"]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 10), layout="constrained")
    for axis, outcome in zip(axes.flat, PRIMARY):
        comparisons = [(fe, "fe_common_support", "固定效应", "#007F86", -.13),
                       (validation, "heldout_firm_type", "森林留出", "#B2552F", .13)]
        for table, method, label, color, offset in comparisons:
            subset = table.loc[table.outcome.eq(outcome) & table.method.eq(method)
                               & table.component.eq("difference")].set_index("type_id").reindex(ids)
            values = subset.estimate_per_10
            axis.errorbar(values, np.arange(len(ids)) + offset,
                          xerr=[values - subset.ci_low_per_10, subset.ci_high_per_10 - values],
                          marker="o", linestyle="none", label=label, color=color, capsize=2, markersize=3.5)
        labels = [f"{TYPE_FIELDS[f][0]}{'低－高' if f in ('size', 'digital') else '高－低'}" if f in TYPE_FIELDS
                  else {**SECTORS, **DETAIL_INDUSTRIES}[f].replace("计算机、通信和其他电子设备制造业", "计算机通信电子设备制造")
                  for f in ids]
        axis.set_yticks(np.arange(len(ids)), labels)
        axis.set_ylim(len(ids) - .45, -.55)
        axis.axvline(0, color=".5", lw=.8)
        axis.grid(axis="x", alpha=.2)
        axis.set_title(OUTCOME_LABEL[outcome])
        axis.set_xlabel("就业对数增长 × 100" if outcome == GROWTH else "占比变化（百分点）")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("企业类型与数字化变动的就业反应差异\nΔD 增加 10 点的组间差 · 共同支撑 · 企业聚类 95% 区间")
    fig.supxlabel("行业组相对制造业，三个制造业大类相对其他制造业。空白为共同支撑或有效企业数不足。", fontsize=10)
    save_plot(fig, figures / "q3_3_type_differences")


def run(panel, tables, figures):
    data = prepare(panel)
    availability(data, tables)
    fixed_effects = fe_tables(data, tables)
    validation = forest_tables(data, tables)
    comparison_table(fixed_effects, validation, tables)
    plot(fixed_effects, validation, figures)
