"""Explain Q3.3 response heterogeneity in firms excluded from discovery."""

import json
from functools import reduce

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from research.descriptive.analysis import PROVINCES, SECTORS

from . import forest, q33
from .common import KEY, align, fit_linear, sample_info
from .q3 import GROWTH, LAG_CORE, adjust_fdr, save_plot


TRAITS = {
    "prior_assets": ("总资产", "亿元"), "prior_employees": ("员工规模", "人"),
    "prior_revenue": ("营业收入", "亿元"), "prior_capital": ("资本密集度", "比率"),
    "prior_labor": ("劳动密集度", "人/亿元资产"), "prior_rd": ("研发密集度", "比率"),
    "prior_skill": ("本科及以上占比", "比率"), "prior_founding": ("企业年龄", "年"),
    "prior_listing": ("上市年限", "年"), "lag1_z_roa": ("总资产收益率", "比率"),
    "prior_growth": ("营收增速", "比率"), "lag1_z_cashflow_ratio": ("经营现金流/资产", "比率"),
    "lag1_z_leverage": ("资产负债率", "比率"), "lag1_z_top1_share": ("第一大股东持股比", "比率"),
    "prior_D": ("期初数字化综合指数", "指数点"), "prior_x_text_score": ("披露强度得分", "指数点"),
    "prior_x_tech_score": ("技术广度得分", "指数点"), "prior_x_asset_score": ("数字无形资产得分", "指数点"),
    "prior_y_technical_share": ("期初技术人员占比", "比率"),
    "prior_y_production_share": ("期初生产人员占比", "比率"),
}
INDUSTRY = {**SECTORS, **q33.DETAIL_INDUSTRIES}
EXTRAS = ["prior_labor", "prior_rd", "prior_skill", "prior_founding"]


def prepare_profiles(panel, *, founding=None):
    data = q33.prepare(panel, founding=founding)
    data["revenue_100m"] = data.z_operating_revenue.where(data.z_operating_revenue.gt(0)) / 1e8
    data = align(data, ["revenue_100m", "x_text_score", "x_tech_score", "x_asset_score"], 1, "prior_")
    data["prior_revenue"] = data.pop("prior_revenue_100m")
    data["prior_assets"] = np.exp(data.prior_size) / 1e8
    data["prior_employees"] = np.exp(data.prior_E)
    data["sector"] = data.prior_industry.str[0]
    data["sector_detail"] = data.prior_industry.where(data.prior_industry.isin(q33.DETAIL_INDUSTRIES), data.sector)
    data["province"] = data.lag1_z_province.str[:2]
    return data


def fit_forest(data, outcome, heldout, expanded):
    extra = list(dict.fromkeys([*EXTRAS, *TRAITS])) if expanded else EXTRAS
    work, test, features = q33.forest_sample(data, outcome, heldout, extra)
    # Merge the untouched covariates back for interpretable profiles and missingness.
    raw = work[KEY].merge(data, on=KEY, validate="one_to_one")
    train = raw.loc[~raw.stock_code.isin(heldout)].reset_index(drop=True)
    if expanded:
        # Replace the historical industry code with a compact sector + detail basis.
        work["lag1_z_industry"] = raw.sector_detail
    print(f"Q3.3 profiles {outcome}, {'expanded' if expanded else 'original'}, {len(work):,} firm-years", flush=True)
    _, predictions, calibration, oob = forest._train(
        work, outcome, features, treatment=q33.TREATMENT, test=test, seed=q33.SEED, return_oob=True,
    )
    validation = pd.concat([raw.iloc[test].reset_index(drop=True), predictions], axis=1)
    return train, validation, oob, calibration


def support(data, floor, groups):
    by_group = data.loc[data.group.isin(groups)].groupby("group", observed=True).d_hat
    ranges = by_group.quantile([.05, .95]).unstack().reindex(groups)
    bounds = ranges[.05].max(skipna=False), ranges[.95].min(skipna=False)
    inside = data.loc[data.d_hat.between(*bounds) & data.variance.ge(floor) & data.score.notna()]
    return inside, bounds


def profile(data, model, outcome):
    """Raw group distributions and high−low descriptive differences."""
    rows = []
    fields = {field: [(label, unit, data[field].astype(float))] for field, (label, unit) in TRAITS.items()}
    for field, labels in [("sector_detail", INDUSTRY), ("province", PROVINCES)]:
        fields[field] = [(labels.get(level, level), "占比", data[field].eq(level).astype(float))
                         for level in sorted(data[field].dropna().unique())
                         if data.loc[data[field].eq(level), "stock_code"].nunique() >= q33.MIN_FIRMS]
    for field, values in fields.items():
        for label, unit, column in values:
            comparable = data.assign(score=column).dropna(subset="score")
            metadata = dict(model=model, outcome=outcome, feature=field, label=label, unit=unit)
            counts = comparable.groupby("group", observed=True).stock_code.nunique()
            group_rows = {}
            for group, part in comparable.groupby("group", observed=True):
                values = part.score
                n_supporters = part.loc[values.ne(0), "stock_code"].nunique() if unit == "占比" else counts[group]
                if n_supporters < 5:
                    continue
                group_rows[group] = values
                rows.append(dict(metadata, component=group, n_obs=len(part), n_firms=counts[group],
                                 nonmissing_firm_year_share=len(part) / data.group.eq(group).sum(),
                                 mean=values.mean(), p25=values.quantile(.25) if unit != "占比" else np.nan,
                                 median=values.median() if unit != "占比" else np.nan,
                                 p75=values.quantile(.75) if unit != "占比" else np.nan))
            if {"low", "high"} <= group_rows.keys():
                ends = comparable.loc[comparable.group.isin(["low", "high"])]
                contrast = list(forest._score_contrast(ends, "low", "high"))[-1]
                pooled = np.sqrt(np.mean([group_rows[group].var(ddof=0) for group in ("low", "high")]))
                rows.append(dict(metadata, component="difference", **contrast,
                                 standardized_difference=contrast["estimate"] / pooled if pooled > 0 else np.nan))
    return rows


def projection(training, validation, oob, outcome, floor):
    """Project held-out orthogonal scores on training-reference trait ranks."""
    block = validation.loc[validation.variance.ge(floor) &
                           validation.d_hat.between(*oob.d_hat.quantile([.01, .99])) &
                           validation.score.notna()].reset_index(drop=True)
    rows = []
    missing = []
    ranges = {}
    for field in TRAITS:
        support_values = np.sort(training[field].dropna().to_numpy(dtype=float))
        q25, q75 = np.quantile(support_values, [.25, .75])
        ranges[field] = q25, q75
        values = block[field].to_numpy(dtype=float)
        lower = np.searchsorted(support_values, values, side="left")
        upper = np.searchsorted(support_values, values, side="right")
        block[field] = np.where(np.isfinite(values), (lower + upper) / (2 * len(support_values)), .5)
        flag = f"missing_{field}"
        if np.isnan(values).any():
            block[flag] = np.isnan(values).astype(float)
            missing.append(flag)
    adjustment = ["sector_detail", "province"]
    digital = [x for x in TRAITS if x.startswith("prior_x_")]
    # Report the three components together and the composite in a separate joint fit.
    joint = [field for field in TRAITS if field != "prior_D"]
    controls = [*adjustment, *missing]
    terms = [("joint_components", joint, controls), ("joint_composite", ["prior_D"],
              [*controls, *(field for field in joint if field not in digital)])]
    terms.extend(("single_trait", [field], controls) for field in TRAITS)
    for spec, features, covariates in terms:
        for result in fit_linear(block, "score", features, covariates, effects=("year",)):
            field = result["term"]
            label, unit = TRAITS[field]
            q25, q75 = ranges[field]
            rows.append(dict(q33.effect(result, outcome), outcome=outcome, spec=spec, feature=field,
                             test_family="single_trait" if spec == "single_trait" else "joint",
                             feature_label=label, feature_unit=unit, training_p25=q25, training_p75=q75,
                             projection_step=.5, **{f"{k}_per_iqr_rank": 500 * result.get(k, np.nan)
                                                    for k in ("estimate", "se", "ci_low", "ci_high")}))
    return rows


def rule_mask(frame, rule):
    """Apply an exported training rule to pre-treatment covariates."""
    masks = []
    for node in rule:
        value = frame[node["field"]].fillna(node["median"]).to_numpy(dtype=np.float32).astype(float)
        masks.append(value <= node["threshold"] if node["op"] == "<=" else value > node["threshold"])
    return reduce(np.logical_and, masks, np.ones(len(frame), dtype=bool))


def leaf_rules(model, features, medians):
    tree = model.tree_

    def walk(node, conditions):
        if tree.children_left[node] == tree.children_right[node]:
            return {node: conditions}
        field = features[tree.feature[node]]
        split = dict(field=field, threshold=float(tree.threshold[node]), median=float(medians[field]))
        return {**walk(tree.children_left[node], [*conditions, dict(split, op="<=")]),
                **walk(tree.children_right[node], [*conditions, dict(split, op=">")])}

    return walk(0, [])


def describe_rule(rule):
    return "，且".join(f"{TRAITS[node['field']][0]} {node['op']} {node['threshold']:.5g}"
                      f" {TRAITS[node['field']][1]}" for node in rule)


def rule_contrasts(training, validation, oob, outcome, floor):
    features = list(TRAITS)
    medians = training[features].median()
    tree_data = training[features].fillna(medians)
    tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=int(.1 * len(tree_data)), random_state=q33.SEED)
    tree.fit(tree_data, oob.prediction * 1000)
    leaves = leaf_rules(tree, features, medians)
    ranked = sorted(leaves, key=lambda leaf: tree.tree_.value[leaf, 0, 0])
    low, high = (leaves[node] for node in (ranked[0], ranked[-1]))
    chosen = validation.assign(group=np.select([rule_mask(validation, low), rule_mask(validation, high)],
                                               ["low", "high"], "middle"))
    inside, bounds = support(chosen, floor, ["low", "high"])
    ends = inside.loc[inside.group.isin(["low", "high"])]
    meta = dict(outcome=outcome, high_rule=json.dumps(high), low_rule=json.dumps(low),
                high_rule_label=describe_rule(high), low_rule_label=describe_rule(low),
                d_hat_low=bounds[0], d_hat_high=bounds[1], variance_floor=floor,
                train_high_slope=tree.tree_.value[ranked[-1], 0, 0],
                train_low_slope=tree.tree_.value[ranked[0], 0, 0],
                train_high_firms=training.loc[rule_mask(training, high), "stock_code"].nunique(),
                train_low_firms=training.loc[rule_mask(training, low), "stock_code"].nunique(),
                validation_high_firms=ends.loc[ends.group.eq("high"), "stock_code"].nunique(),
                validation_low_firms=ends.loc[ends.group.eq("low"), "stock_code"].nunique(),
                validation_high_obs=ends.group.eq("high").sum(),
                validation_low_obs=ends.group.eq("low").sum())
    if min(meta["validation_high_firms"], meta["validation_low_firms"]) < q33.MIN_FIRMS:
        return [dict(meta, method="orthogonal_score", component="difference",
                     **q33.effect(dict(sample_info(ends), status="insufficient_support"), outcome))]
    rows = [dict(meta, method="orthogonal_score", component=group, **q33.effect(dict(row, status="ok"), outcome))
            for group, row in zip(("low", "high", "difference"), forest._score_contrast(ends, "low", "high"))]
    controls = [*LAG_CORE, "prior_D", f"prior_{outcome}", f"prior_square_{outcome}"]
    estimates, _ = q33.fe_pair(ends, f"change_{outcome}", controls, "low", "high")
    rows.extend(dict(meta, method="firm_year_FE", component={"reference": "low", "target": "high"}.get(key, key),
                     **q33.effect(row, outcome)) for key, row in estimates.items())
    return rows


def plot_rules(table, figures):
    fig, axes = plt.subplots(2, 2, figsize=(13, 6), layout="constrained")
    for ax, outcome in zip(axes.flat, q33.PRIMARY):
        ax.axvline(0, color=".55", lw=1)
        rows = table.loc[table.outcome.eq(outcome)].copy()
        ax.set_title(q33.OUTCOME_LABEL[outcome])
        ax.set_xlabel("ΔD 增加 10 点的斜率差（就业对数增长×100）" if outcome == GROWTH
                      else "ΔD 增加 10 点的斜率差（百分点）")
        for method, y, label, color in [("orthogonal_score", 1, "留出正交得分", "#087F85"),
                                         ("firm_year_FE", 0, "同一规则双向固定效应", "#AE5737")]:
            value = rows.loc[rows.method.eq(method)]
            estimate = value.estimate_per_10.to_numpy()
            ax.errorbar(estimate, np.full(len(value), y),
                        xerr=[estimate - value.ci_low_per_10.to_numpy(),
                              value.ci_high_per_10.to_numpy() - estimate],
                        fmt="o", color=color, capsize=3, label=label)
        ax.set_yticks([0, 1], ["固定效应", "正交得分"])
        ax.set_ylim(-.5, 1.5)
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("训练企业发现的高低响应规则 · 留出企业组间差 · 企业聚类 95% 区间")
    save_plot(fig, figures / "q3_3_profile_rule_effects")


def plot_original_profile(table, figures):
    profile = table.loc[table.model.eq("original") & table.component.eq("difference") &
                        table.feature.isin(TRAITS)].dropna(subset="standardized_difference")
    ranked = profile.standardized_difference.abs().nlargest(10).sort_values().index
    display = profile.loc[ranked]
    scale = display.standardized_difference / display.estimate
    fig, ax = plt.subplots(figsize=(8.3, 4.9), layout="constrained")
    ax.axvline(0, color=".55", lw=1)
    ax.errorbar(display.standardized_difference, display.label,
                xerr=[(display.estimate - display.ci_low) * scale,
                      (display.ci_high - display.estimate) * scale],
                fmt="o", color="#087F85", capsize=3)
    ax.set_xlabel("高响应组均值减低响应组均值（组内合并标准差）")
    ax.set_title("净就业增长 · 原森林的留出企业画像")
    fig.supxlabel("共同支撑内特征差异绝对值最大的十项 · 企业聚类 95% 区间", fontsize=9)
    save_plot(fig, figures / "q3_3_profile_composition")


def run(panel, tables, figures):
    data = prepare_profiles(panel)
    heldout = q33.forest_holdout(data)
    profiles, projections, rules, slopes, diagnostics = [], [], [], [], []
    for model, outcome in [("original", GROWTH), *(("expanded", y) for y in q33.PRIMARY)]:
        training, validation, oob, calibration = fit_forest(data, outcome, heldout, model == "expanded")
        floor = validation.train_variance_floor.iloc[0]
        validation["group"] = np.select([validation.prediction.le(validation.train_low),
                                         validation.prediction.ge(validation.train_high)],
                                        ["low", "high"], "middle")
        inside, bounds = support(validation, floor, ["low", "high"])
        profiles.extend(profile(inside, model, outcome))
        ends = inside.loc[inside.group.isin(["low", "high"])]
        for group, result in zip(["low", "high", "difference"], forest._score_contrast(ends, "low", "high")):
            slopes.append(dict(model=model, outcome=outcome, component=group,
                               d_hat_low=bounds[0], d_hat_high=bounds[1], variance_floor=floor,
                               **q33.effect(result, outcome)))
        diagnostics.append(calibration.assign(model=model, outcome=outcome,
                                              training_firms=training.stock_code.nunique(),
                                              heldout_firms=validation.stock_code.nunique(),
                                              training_holdout_overlap=len(set(training.stock_code) & set(validation.stock_code))))
        if model == "expanded":
            projections.extend(projection(training, validation, oob, outcome, floor))
            rules.extend(rule_contrasts(training, validation, oob, outcome, floor))

    profiles = pd.DataFrame(profiles)
    profiles.to_csv(tables / "q3_3_profile_composition.csv", index=False)
    adjust_fdr(pd.DataFrame(projections), ["outcome", "test_family"]).to_csv(
        tables / "q3_3_profile_projection.csv", index=False)
    slopes = pd.DataFrame(slopes)
    contrasts = slopes.component.eq("difference") & slopes.model.eq("expanded")
    slopes.loc[contrasts, "q_value"] = adjust_fdr(slopes.loc[contrasts].copy(), ["model"]).q_value
    slopes.to_csv(tables / "q3_3_profile_forest_slopes.csv", index=False)
    rules = pd.DataFrame(rules)
    differs = rules.component.eq("difference")
    rules.loc[differs, "q_value"] = adjust_fdr(rules.loc[differs].copy(), ["method"]).q_value
    rules.to_csv(tables / "q3_3_profile_rules.csv", index=False)
    pd.concat(diagnostics).to_csv(tables / "q3_3_profile_diagnostics.csv", index=False)
    plot_rules(rules.loc[differs], figures)
    plot_original_profile(profiles, figures)
