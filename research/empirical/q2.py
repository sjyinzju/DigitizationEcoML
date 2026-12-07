"""Education and occupation composition, with paired count/share estimates."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from digitization_ecoml.features import previous_year
from research.descriptive.analysis import EDUCATION, MIN_VALUE_GROUP, OCCUPATION, decompose_group

from .common import CATEGORICAL, CORE, KEY, NUMERIC, complete, difference, fit_dml, fit_linear


GROUPS = {
    "education": ("Q2.1", ["y_bachelor_plus", *EDUCATION], "q_education"),
    "occupation": ("Q2.2", OCCUPATION, "q_occupation"),
}
MAIN = ["y_bachelor_plus", "y_technical", "y_production"]
LABELS = dict(zip(
    [*EDUCATION, *OCCUPATION, "y_bachelor_plus", "technical_minus_production", "finance_minus_sales"],
    ["研究生及以上", "本科", "专科", "高中及以下", "其他学历", "技术", "生产", "财务", "销售",
     "其他岗位", "本科及以上", "技术−生产", "财务−销售"],
))
LEVEL_CONTROL = [f"lag1_{field}" for field in CORE]
LEVEL_NUMERIC = [f"lag1_{field}" for field in NUMERIC]
LEVEL_CAT = [f"lag1_{field}" for field in CATEGORICAL]
SIGN = {-1: "contraction", 0: "unchanged", 1: "expansion"}
DIGITAL_SIGN = {-1: "decreased", 0: "unchanged", 1: "increased"}
MIN_PUBLIC_FIRMS = 10
TREATMENTS = {
    "D": ("x_digital_composite", "指数点", 10),
    "D_text": ("x_text_intensity", "次/万中文字符", 1),
    "x_tech_breadth": ("x_tech_breadth", "类", 1),
    "asset_pp": ("x_digital_asset_share", "百分点", 1),
    "x_digital_no_text": ("x_digital_no_text", "两维指数点", 10),
    "x_digital_no_tech": ("x_digital_no_tech", "两维指数点", 10),
    "x_digital_no_asset": ("x_digital_no_asset", "两维指数点", 10),
}


def get_targets(category):
    return f"{category}_share", f"log1p_{category}"


def record(rows, row, question, category, outcome, estimator, spec, learner="", controls=(), treatment="D"):
    share = outcome.endswith("_share") or outcome == "share_gap"
    label = "share" if share else "log_count"
    field, treatment_unit, stride = TREATMENTS[treatment]
    identifier = f"{question}:{category}:{label}:{spec}:{learner or estimator}:{field}"
    effect = lambda value: 100 * value if share else 100 * np.expm1(value)
    unit = "百分点" if share else "1+人数比例变化（%）"
    if outcome == "log_count_gap":
        unit = "两类 1+人数之比的变化（%）"
    rows.append({
        "question_id": question, "estimate_id": identifier, "sample_id": row["sample_hash"], "spec_id": spec,
        "category": category, "outcome": outcome, "outcome_scale": label, "estimator": estimator,
        "learner": learner, "relation": "difference" if estimator in ("FD", "panel DML") else "level",
        "treatment": field, "treatment_unit": treatment_unit, "control_set": "|".join(controls),
        "fixed_effects": "stock_code|year" if estimator == "TWFE" else "year",
        **row,
        "contrast_value": stride, "effect_value": effect(stride * row.get("estimate", np.nan)),
        "effect_ci_low": effect(stride * row.get("ci_low", np.nan)),
        "effect_ci_high": effect(stride * row.get("ci_high", np.nan)),
        "effect_unit": unit,
        "iqr_effect": effect(row.get("estimate", np.nan) * row.get("iqr", np.nan)),
        "iqr_effect_ci_low": effect(row.get("ci_low", np.nan) * row.get("iqr", np.nan)),
        "iqr_effect_ci_high": effect(row.get("ci_high", np.nan) * row.get("iqr", np.nan)),
        "status_detail": {
            "insufficient_clusters": "剔除固定效应单例后不足两家企业",
            "no_identified_variation": "固定效应和控制变量调整后，指数无可识别变异",
        }.get(row["status"], ""),
    })


def run_twfe(frame, question, category, targets, spec, rows, treatment="D"):
    for target in targets:
        row = fit_linear(frame, target, treatment, LEVEL_NUMERIC, ("stock_code", "year"))[0]
        record(rows, row, question, category, target, "TWFE", spec, controls=LEVEL_NUMERIC, treatment=treatment)


def fd_controls(frame):
    """Use legal differences of sector and province indicators for categorical covariates."""
    current = frame[LEVEL_CAT].astype(str)
    prior = frame[[f"prev_{field}" for field in LEVEL_CAT]].set_axis(LEVEL_CAT, axis=1).astype(str)
    current[LEVEL_CAT[0]] = current[LEVEL_CAT[0]].str[0]
    prior[LEVEL_CAT[0]] = prior[LEVEL_CAT[0]].str[0]
    dummy = pd.get_dummies(pd.concat([current, prior], ignore_index=True), drop_first=True, dtype=float)
    n = len(frame)
    change = dummy.iloc[:n].to_numpy() - dummy.iloc[n:].to_numpy()
    active = np.any(change != 0, axis=0)
    columns = [f"change_{field}" for field in dummy.columns[active]]
    numeric = [f"delta_{field}" for field in LEVEL_NUMERIC]
    return frame.join(pd.DataFrame(change[:, active], index=frame.index, columns=columns)), [*numeric, *columns]


def panel_estimates(pair, question, category, config, rows, diagnostics):
    targets = get_targets(category)
    predictors = [*LEVEL_CONTROL, *[f"prev_{field}" for field in LEVEL_CONTROL]]
    for target in targets:
        fd = difference(pair, target, "D", LEVEL_CONTROL)
        linear, controls = fd_controls(fd)
        record(rows, fit_linear(linear, target, "D", controls)[0], question, category, target,
               "FD", "paired_adjacent", controls=controls)
        # RF checks the headline share relationships. LASSO handles both outcomes on every pair.
        learners = ("lasso", "rf") if target.endswith("_share") else ("lasso",)
        for learner in learners:
            row, details = fit_dml(fd, target, "D", predictors, learner, config)
            record(rows, row, question, category, target, "panel DML", "paired_adjacent",
                   learner, predictors)
            diagnostics.extend({"estimate_id": rows[-1]["estimate_id"], **item} for item in details)


def coverage_summary(frame, level_valid, category, quality):
    target, transformed = get_targets(category)
    industry = frame.z_industry.str[0]
    result = []
    groups = {"all": frame.index, **{str(year): g.index for year, g in frame.groupby("year")}}
    groups.update({f"sector_{label}": g.index for label, g in frame.groupby(industry)})
    groups["nonfinancial"] = frame.index[frame.is_financial.eq(False).fillna(False)]
    for name, idx in groups.items():
        part = frame.loc[idx]
        usable = level_valid.loc[idx]
        share = part[target].notna()
        count = part[transformed].notna()
        recovered = part[quality].eq("recovered")
        mixed_other = part[quality].eq("other_conflict")
        result.append({
            "category": category, "group": name, "panel_n": len(part),
            "valid_share": share.sum(), "valid_count": count.sum(), "valid_share_fraction": share.mean(),
            "valid_count_zero": part[category].eq(0).sum(),
            "valid_count_zero_recovered_group": (part[category].eq(0) & recovered).sum(),
            "group_other_conflict": mixed_other.sum(),
            "other_conflict_pair_unavailable": (mixed_other & ~(share & count)).sum(),
            "valid_pair_with_text": (share & count & part.D_text.notna()).sum(),
            "valid_pair_with_composite": (share & count & part.D.notna()).sum(),
            "eligible_pair": (share & count & usable).sum(),
            "eligible_pair_firms": part.loc[share & count & usable, "stock_code"].nunique(),
            "eligible_pair_recovered_group": (share & count & usable & recovered).sum(),
            "eligible_pair_without_group_recovery": (share & count & usable & ~recovered).sum(),
        })
    return result


def transition_table(frame, category, quality):
    share = f"{category}_share"
    outcomes = ["y_employees", category, share]
    fields = [*outcomes, "D", quality]
    prior = previous_year(frame, fields)
    good = (frame[outcomes].notna().all(axis=1) & prior[outcomes].notna().all(axis=1)
            & frame[quality].ne("conflict") & prior[quality].ne("conflict"))
    after, before = frame.loc[good], prior.loc[good]
    # Cross-multiply counts and totals to compare fractions with exact ties.
    numerator = after[category] * before.y_employees - before[category] * after.y_employees
    delta = after[["stock_code"]].assign(
        employment_change=np.sign(after.y_employees - before.y_employees).map(SIGN),
        count_change=np.sign(after[category] - before[category]).map(SIGN),
        share_change=np.sign(numerator).map(SIGN),
    )
    direction_fields = ["count_change", "share_change"]
    combinations = pd.MultiIndex.from_product([SIGN.values(), SIGN.values()], names=direction_fields)
    rows = []
    common = delta.loc[after.D.notna() & before.D.notna()]
    for sample, selected in [("all_employment_pairs", delta), ("composite_pairs", common)]:
        for label, group in [("all", selected), *selected.groupby("employment_change", sort=False)]:
            cells = group.groupby(direction_fields).stock_code.agg(n_pairs="size", n_firms="nunique")
            for (count, share), cell in cells.reindex(combinations, fill_value=0).iterrows():
                rows.append({"category": category, "sample": sample, "employment_change": label,
                             "count_change": count, "share_change": share, "n_pairs": cell.n_pairs,
                             "n_firms": cell.n_firms, "group_n": len(group), "group_firms": group.stock_code.nunique(),
                             "fraction": cell.n_pairs / len(group) if len(group) else np.nan})
    return rows


def decomposition(panel, level_valid):
    """Regroup D4's midpoint decomposition by composite and employment change."""
    frame = panel
    fields = ["y_employees", "D", "q_education", "q_occupation", *EDUCATION, *OCCUPATION]
    prior = previous_year(frame, fields)
    prior_complete = previous_year(frame.assign(level_valid=level_valid), ["level_valid"]).level_valid.eq(True)
    delta_total = frame.y_employees - prior.y_employees
    # Midranks come from an integer lattice. Rounding removes sub-lattice floating-point noise.
    digital_change = (frame.D - prior.D).round(10)
    rows = []
    for family, categories in (("education", EDUCATION), ("occupation", OCCUPATION)):
        quality = f"q_{family}"
        closed = frame[categories].sum(axis=1, min_count=len(categories)).eq(frame.y_employees)
        prior_closed = prior[categories].sum(axis=1, min_count=len(categories)).eq(prior.y_employees)
        closed_pair = (closed & prior_closed & frame.y_employees.gt(0) & prior.y_employees.gt(0)
                       & frame[quality].ne("conflict") & prior[quality].ne("conflict"))
        eligible = closed_pair & digital_change.notna()
        recovered = frame[quality].eq("recovered") | prior[quality].eq("recovered")
        for sample, good in [
            ("all_closed", closed_pair),
            ("all", eligible), ("two_period_complete", eligible & level_valid & prior_complete),
            ("neither_year_recovered", eligible & ~recovered),
        ]:
            selected = frame.loc[good, KEY].assign(
                employment_change=np.sign(delta_total.loc[good]).map(SIGN),
                digital_direction=np.sign(digital_change.loc[good]).map(DIGITAL_SIGN),
            )
            partitions = [("all", "all", selected)]
            if sample in ("all", "all_closed"):
                partitions.extend(("all", label, part) for label, part in selected.groupby("employment_change"))
            if sample == "all":
                for direction, subset in selected.groupby("digital_direction"):
                    partitions.append((direction, "all", subset))
                    partitions.extend((direction, label, part) for label, part in subset.groupby("employment_change"))
            for direction, label, part in partitions:
                out = decompose_group(frame, prior, delta_total, recovered, part, categories,
                                      family, sample, direction, label)
                if len(part) >= MIN_VALUE_GROUP:
                    total = out[0]["total_employment_change"]
                    np.testing.assert_allclose(
                        [sum(row["scale_component"] for row in out),
                         sum(row["mix_component"] for row in out),
                         sum(row["category_change"] for row in out)],
                        [total, 0, total], atol=1e-6,
                    )
                show = len(part) >= MIN_VALUE_GROUP and part.stock_code.nunique() >= MIN_PUBLIC_FIRMS
                initial = prior.loc[part.index, "y_employees"].sum() if show else np.nan
                fields_to_scale = ("total_employment_change", "category_change", "scale_component", "mix_component")
                for row in out:
                    row["initial_employment"] = initial
                    row["status"] = "ok" if show else "low_support"
                    for field in fields_to_scale:
                        if not show:
                            row[field] = np.nan
                        row[f"{field}_per100"] = 100 * row[field] / initial
                rows.extend(out)
    return pd.DataFrame(rows)


def add_fdr(frame):
    frame["q_value"] = np.nan
    details = frame.loc[frame.spec_id.isin(
        ["paired_level", "family_common", "family_contrast", "paired_adjacent"]
    ) & frame.p_value.notna()]
    for _, group in details.groupby(["question_id", "spec_id", "estimator", "learner", "outcome_scale"]):
        frame.loc[group.index, "q_value"] = false_discovery_control(group.p_value)


def coefficient_figure(frame, ordered, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), sharey=True, layout="constrained")
    y = np.arange(len(ordered))
    series = [("paired_level", "", "企业与年度固定效应", "o", "#007F86", .22),
              ("family_common", "", "细分类共同样本固定效应", "s", "#38649A", 0),
              ("paired_adjacent", "lasso", "面板 DML（LASSO）", "D", "#B2552F", -.22)]
    for ax, scale, heading in zip(axes, ["share", "log_count"], ["占比变化（百分点）", "1+人数的比例变化（%）"]):
        for spec, learner, label, marker, color, jitter in series:
            data = frame.loc[frame.spec_id.eq(spec) & frame.learner.eq(learner) &
                             frame.outcome_scale.eq(scale)].set_index("category").reindex(ordered)
            keep = data.effect_value.notna().to_numpy()
            if keep.any():
                x = data.effect_value
                err = np.vstack([x - data.effect_ci_low, data.effect_ci_high - x])
                ax.errorbar(x[keep], y[keep] + jitter, xerr=err[:, keep], fmt=marker,
                            markersize=4.5, capsize=2, color=color, label=label)
        ax.axvline(0, color="#536570", lw=.8)
        ax.grid(axis="x", alpha=.26)
        ax.set_title(heading)
    axes[0].set_yticks(y, [LABELS[category] for category in ordered])
    axes[0].invert_yaxis()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle(title + "\n2015–2023 · 综合指数每高 10 点或年度增幅每多 10 点 · 企业聚类 95% 区间")
    fig.savefig(path, dpi=210)
    plt.close(fig)


def transition_figure(table, path):
    table = table.loc[table["sample"].eq("all_employment_pairs")]
    groups = [
        ("expansion", "contraction", "净就业扩张 · 人数增、份额降", "#007F86"),
        ("contraction", "expansion", "净就业收缩 · 人数减、份额升", "#B2552F"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (group, share, label, color) in zip(axes, groups):
        cell = table.loc[table.employment_change.eq(group) & table.count_change.eq(group) &
                         table.share_change.eq(share)].set_index("category").reindex(MAIN)
        bars = ax.bar(np.arange(len(MAIN)), 100 * cell.fraction, width=.55, color=color)
        ax.bar_label(bars, fmt="%.1f%%", padding=4)
        ax.margins(y=.18)
        ax.set_xticks(np.arange(len(MAIN)), [f"{LABELS[c]}\n{cell.loc[c, 'group_n']:,} 对" for c in MAIN])
        ax.set_title(label)
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("同组相邻企业年度对的占比（%）")
    fig.suptitle("人数与占比的反向变化\n2016–2023 · 分类人数和份额两期均有效的相邻企业年度对")
    fig.savefig(path, dpi=210)
    plt.close(fig)


def decomposition_figure(table, path):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.8), sharey="row", layout="constrained")
    for i, (family, name) in enumerate([("education", "学历"), ("occupation", "岗位")]):
        for j, (direction, label) in enumerate([("expansion", "净就业扩张"), ("contraction", "净就业收缩")]):
            ax = axes[i, j]
            data = table.loc[table.family.eq(family) & table["sample"].eq("all") &
                             table.employment_change.eq(direction)]
            categories = EDUCATION if family == "education" else OCCUPATION
            x = np.arange(len(categories))
            group_sizes = []
            for digital, digital_label, offset, color in [
                ("increased", "综合得分上升", -.22, "#007F86"),
                ("unchanged", "综合得分持平", 0, "#7A828C"),
                ("decreased", "综合得分下降", .22, "#B2552F"),
            ]:
                grouped = data.loc[data.digitization_change.eq(digital)].set_index("category").reindex(categories)
                ax.bar(x + offset, grouped.category_change_per100, .20, label=digital_label, color=color)
                group_sizes.append(f"{int(grouped.n.fillna(0).max()):,}")
            ax.set_xticks(x, [LABELS[c] for c in categories])
            ax.set_title(f"{name} · {label}（{' / '.join(group_sizes)} 对）")
            ax.grid(axis="y", alpha=.25)
            ax.axhline(0, color="#536570", lw=.8)
            if j == 0:
                ax.set_ylabel("每百名期初员工的分类人数变化")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("按数字化综合得分变动分组的分类人数变化\n"
                 "2016–2023 · 同一企业相邻两期分类闭合 · 样本量按上升 / 持平 / 下降列出\n"
                 f"条形显示至少 {MIN_VALUE_GROUP} 对且至少 {MIN_PUBLIC_FIRMS} 家企业的分组")
    fig.savefig(path, dpi=210)
    plt.close(fig)


def run(panel, history, config, tables, figures):
    frame = panel.assign(
        y_bachelor_plus=panel[["y_bachelor", "y_postgraduate"]].sum(axis=1, min_count=2),
        asset_pp=100 * panel.x_digital_asset_share,
    )
    categories = [category for _, names, _ in GROUPS.values() for category in names]
    for category in categories:
        frame[f"log1p_{category}"] = np.log1p(frame[category].astype(float))
    controls_valid = frame[LEVEL_CONTROL].notna().all(axis=1)
    controls_valid &= np.isfinite(frame[LEVEL_NUMERIC].astype(float)).all(axis=1)
    controls_valid = (controls_valid & frame.lag1_q_financial.ne("conflict")).fillna(False)
    level_valid = controls_valid & frame.D.notna()

    rows, diagnostic, coverage, transitions = [], [], [], []
    for family, (question, names, quality) in GROUPS.items():
        valid = level_valid & frame[quality].ne("conflict")
        for category in names:
            share, count = get_targets(category)
            targets = [share, count]
            coverage.extend(coverage_summary(frame, valid, category, quality))
            transitions.extend(transition_table(frame, category, quality))
            pair = complete(frame.loc[valid], targets)
            run_twfe(pair, question, category, targets, "paired_level", rows)
            if family == "education":
                run_twfe(pair.loc[pair[quality].ne("recovered")], question, category, targets,
                         "no_group_recovery", rows)
            if category not in MAIN:
                continue
            original = complete(frame.loc[controls_valid & frame[quality].ne("conflict")], ["D_text", *targets])
            run_twfe(original, question, category, targets, "text_original_sample", rows, "D_text")
            for treatment in list(TREATMENTS)[1:]:
                run_twfe(pair, question, category, targets, "measurement_common", rows, treatment)
            available = complete(frame.loc[valid], [share])
            if len(available) != len(pair):
                run_twfe(available, question, category, [share], "share_available", rows)
            panel_estimates(pair, question, category, config, rows, diagnostic)
            if category == "y_production":
                for subgroup, selected in {
                    "nonfinancial": pair.is_financial.eq(False),
                    "manufacturing": pair.z_industry.str.startswith("C", na=False),
                }.items():
                    run_twfe(pair.loc[selected], question, category, targets, subgroup, rows)

        shared = complete(frame.loc[valid], [target for category in names for target in get_targets(category)])
        for category in names:
            run_twfe(shared, question, category, get_targets(category), "family_common", rows)
        if family == "occupation":
            for left, right in [("y_technical", "y_production"), ("y_finance", "y_sales")]:
                label = f"{left.removeprefix('y_')}_minus_{right.removeprefix('y_')}"
                left_share, left_count = get_targets(left)
                right_share, right_count = get_targets(right)
                contrast = shared.assign(share_gap=shared[left_share] - shared[right_share],
                                         log_count_gap=shared[left_count] - shared[right_count])
                run_twfe(contrast, question, label, ["share_gap", "log_count_gap"], "family_contrast", rows)

    estimates = pd.DataFrame(rows)
    add_fdr(estimates)
    comparison = estimates.loc[
        estimates.estimator.eq("TWFE") & estimates.category.isin(MAIN) &
        estimates.spec_id.isin(["paired_level", "text_original_sample", "measurement_common"])
    ].copy()
    comparison["measurement_stage"] = np.select(
        [comparison.spec_id.eq("text_original_sample"), comparison.treatment.eq("x_text_intensity"),
         comparison.treatment.eq("x_digital_composite")],
        ["1_original_text", "2_aligned_text", "3_aligned_composite"], default="aligned_components",
    )
    comparison = comparison.sort_values(["question_id", "category", "outcome_scale", "measurement_stage", "treatment"])
    paired = estimates.loc[estimates.spec_id.isin(["paired_level", "paired_adjacent"]) &
                           ~estimates.learner.eq("rf")].pivot(
        index=["category", "spec_id", "estimator", "learner", "sample_id", "n_obs", "n_firms",
               "treatment_unit", "contrast_value"],
        columns="outcome_scale",
        values=["estimate_id", "effect_value", "effect_ci_low", "effect_ci_high", "q_value", "status_detail"],
    )
    paired.columns = [f"{scale}_{metric}" for metric, scale in paired.columns]
    paired = paired.reset_index()
    if paired[["share_estimate_id", "log_count_estimate_id"]].isna().any().any():
        raise ValueError("Q2.3 人数和占比估计使用了不同的样本")
    paired["count_direction"] = np.select(
        [paired.log_count_effect_ci_low.gt(0), paired.log_count_effect_ci_high.lt(0),
         paired.log_count_effect_value.isna()],
        ["绝对人数正向关联", "绝对人数负向关联", "绝对人数无有效估计"],
        default="绝对人数方向尚未确定",
    )
    paired["share_direction"] = np.select(
        [paired.share_effect_ci_low.gt(0), paired.share_effect_ci_high.lt(0),
         paired.share_effect_value.isna()],
        ["份额正向关联", "份额负向关联", "份额无有效估计"],
        default="份额方向尚未确定",
    )
    paired.insert(0, "question_id", "Q2.3")
    transition = pd.DataFrame(transitions)
    decomp = decomposition(frame, level_valid)
    for name, data in {
        "q2_estimates": estimates, "q2_oof": pd.DataFrame(diagnostic), "q2_coverage": pd.DataFrame(coverage),
        "q2_measurement_comparison": comparison, "q2_pairs": paired,
        "q2_transitions": transition, "q2_decomposition": decomp,
    }.items():
        data.to_csv(tables / f"{name}.csv", index=False)

    coefficient_figure(estimates.loc[estimates.question_id.eq("Q2.1")], GROUPS["education"][1],
                       "数字化综合指数与学历人员占比及人数", figures / "q2_education.png")
    coefficient_figure(estimates.loc[estimates.question_id.eq("Q2.2")], GROUPS["occupation"][1],
                       "数字化综合指数与岗位占比及人数", figures / "q2_occupation.png")
    transition_figure(transition, figures / "q2_transitions.png")
    decomposition_figure(decomp, figures / "q2_decomposition.png")
