"""Education and occupation composition, with paired count/share estimates."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from digitization_ecoml.features import previous_year
from research.descriptive.analysis import EDUCATION, OCCUPATION, decompose_group

from .common import CATEGORICAL, CORE, KEY, NUMERIC, complete, difference, fit_dml, fit_linear


GROUPS = {
    "education": ("Q2.1", ["y_bachelor_plus", *EDUCATION[:-1]], "q_education"),
    "occupation": ("Q2.2", OCCUPATION[:-1], "q_occupation"),
}
MAIN = ["y_bachelor_plus", "y_technical", "y_production"]
LABELS = dict(zip(
    [*EDUCATION, *OCCUPATION, "y_bachelor_plus", "technical_minus_production", "finance_minus_sales"],
    ["研究生", "本科", "专科", "高中及以下", "其他学历", "技术", "生产", "财务", "销售",
     "其他岗位", "本科及以上", "技术−生产", "财务−销售"],
))
LEVEL_CONTROL = [f"lag1_{field}" for field in CORE]
LEVEL_NUMERIC = [f"lag1_{field}" for field in NUMERIC]
LEVEL_CAT = [f"lag1_{field}" for field in CATEGORICAL]
SIGN = {-1: "contraction", 0: "unchanged", 1: "expansion"}
DIGITAL_SIGN = {-1: "decreased", 0: "unchanged", 1: "increased"}
MIN_PUBLIC_FIRMS = 10


def get_targets(category):
    return f"{category}_share", f"log1p_{category}"


def record(rows, row, question, category, outcome, estimator, spec, learner="", controls=()):
    share = outcome.endswith("_share") or outcome == "share_gap"
    label = "share" if share else "log_count"
    identifier = f"{question}:{category}:{label}:{spec}:{learner or estimator}"
    effect = lambda value: 100 * value if share else 100 * np.expm1(value)
    unit = "百分点" if share else "1+人数比例变化（%）"
    if outcome == "log_count_gap":
        unit = "两类 1+人数之比的变化（%）"
    rows.append({
        "question_id": question, "estimate_id": identifier, "sample_id": row["sample_hash"], "spec_id": spec,
        "category": category, "outcome": outcome, "outcome_scale": label, "estimator": estimator,
        "learner": learner, "relation": "difference" if estimator in ("FD", "panel DML") else "level",
        "treatment": "D", "treatment_unit": "次/万字", "control_set": "|".join(controls),
        "fixed_effects": "stock_code|year" if estimator == "TWFE" else "year",
        **row,
        "contrast_value": 1, "effect_value": effect(row.get("estimate", np.nan)),
        "effect_ci_low": effect(row.get("ci_low", np.nan)), "effect_ci_high": effect(row.get("ci_high", np.nan)),
        "effect_unit": unit,
        "iqr_effect": effect(row.get("estimate", np.nan) * row.get("iqr", np.nan)),
    })


def run_twfe(frame, question, category, targets, spec, rows):
    for target in targets:
        row = fit_linear(frame, target, "D", LEVEL_NUMERIC, ("stock_code", "year"))[0]
        record(rows, row, question, category, target, "TWFE", spec, controls=LEVEL_NUMERIC)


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
    for name, idx in groups.items():
        part = frame.loc[idx]
        usable = level_valid.loc[idx]
        share = part[target].notna()
        count = part[transformed].notna()
        recovered = part[quality].eq("recovered")
        result.append({
            "category": category, "group": name, "panel_n": len(part),
            "valid_share": share.sum(), "valid_count": count.sum(), "valid_share_fraction": share.mean(),
            "valid_count_zero": part[category].eq(0).sum(),
            "valid_count_zero_recovered_group": (part[category].eq(0) & recovered).sum(),
            "valid_pair_with_text": (share & count & part.D.notna()).sum(),
            "eligible_pair": (share & count & usable).sum(),
            "eligible_pair_firms": part.loc[share & count & usable, "stock_code"].nunique(),
            "eligible_pair_recovered_group": (share & count & usable & recovered).sum(),
        })
    return result


def transition_table(frame, category, quality):
    fields = ["y_employees", category, f"{category}_share", "D", quality]
    prior = previous_year(frame, fields)
    good = (frame[fields[:-1]].notna().all(axis=1) & prior[fields[:-1]].notna().all(axis=1)
            & frame[quality].ne("conflict") & prior[quality].ne("conflict"))
    delta = frame.loc[good, fields[:-1]] - prior.loc[good, fields[:-1]]
    delta = delta.assign(stock_code=frame.loc[good, "stock_code"],
                         employment_change=np.sign(delta.y_employees).map(SIGN),
                         count_change=np.sign(delta[category]).map(SIGN),
                         share_change=np.sign(delta[f"{category}_share"]).map(SIGN))
    direction_fields = ["count_change", "share_change"]
    either_unchanged = delta[direction_fields].eq("unchanged").any(axis=1)
    delta.loc[either_unchanged, direction_fields] = "either_unchanged"
    rows = []
    for label, group in [("all", delta), *delta.groupby("employment_change", sort=False)]:
        cells = group.groupby(direction_fields, sort=False).stock_code.agg(n_pairs="size", n_firms="nunique")
        if cells.n_firms.lt(MIN_PUBLIC_FIRMS).any():
            continue
        for (count, share), cell in cells.iterrows():
            rows.append({"category": category, "employment_change": label, "count_change": count,
                         "share_change": share, "n_pairs": cell.n_pairs, "n_firms": cell.n_firms,
                         "group_n": len(group), "fraction": cell.n_pairs / len(group)})
    return rows


def decomposition(panel, level_valid):
    """Regroup D4's midpoint decomposition by the exact sign of the text change."""
    frame = panel.copy()
    fields = ["y_employees", "D", "q_education", "q_occupation", *EDUCATION, *OCCUPATION]
    prior = previous_year(frame, fields)
    prior_complete = previous_year(frame.assign(level_valid=level_valid), ["level_valid"]).level_valid.eq(True)
    delta_total = frame.y_employees - prior.y_employees
    text_change = frame.D - prior.D
    rows = []
    for family, categories in (("education", EDUCATION), ("occupation", OCCUPATION)):
        quality = f"q_{family}"
        closed = frame[categories].sum(axis=1, min_count=len(categories)).eq(frame.y_employees)
        prior_closed = prior[categories].sum(axis=1, min_count=len(categories)).eq(prior.y_employees)
        eligible = (closed & prior_closed & text_change.notna() & frame[quality].ne("conflict")
                    & prior[quality].ne("conflict"))
        recovered = frame[quality].eq("recovered") | prior[quality].eq("recovered")
        for sample, good in [
            ("all", eligible), ("two_period_complete", eligible & level_valid & prior_complete),
            ("neither_year_recovered", eligible & ~recovered),
        ]:
            selected = frame.loc[good, KEY].assign(
                employment_change=np.sign(delta_total.loc[good]).map(SIGN),
                text_direction=np.sign(text_change.loc[good]).map(DIGITAL_SIGN),
            )
            partitions = [("all", "all", selected)]
            # Publish each dimension's marginal groups. Crossed breakdowns can expose rare cells.
            if sample == "all":
                partitions.extend((direction, "all", part) for direction, part in selected.groupby("text_direction"))
                partitions.extend(("all", label, part) for label, part in selected.groupby("employment_change"))
            for direction, label, part in partitions:
                if part.stock_code.nunique() < MIN_PUBLIC_FIRMS:
                    continue
                out = decompose_group(frame, prior, delta_total, recovered, part, categories,
                                      family, sample, direction, label)
                if len(part) >= 20:
                    total = out[0]["total_employment_change"]
                    np.testing.assert_allclose(
                        [sum(row["scale_component"] for row in out),
                         sum(row["mix_component"] for row in out),
                         sum(row["category_change"] for row in out)],
                        [total, 0, total], atol=1e-6,
                    )
                rows.extend(out)
    return pd.DataFrame(rows)


def add_fdr(frame):
    frame["q_value"] = np.nan
    details = frame.loc[frame.spec_id.eq("family_common") & ~frame.category.isin(MAIN)]
    for _, group in details.groupby(["question_id", "outcome_scale"]):
        p = group.p_value.sort_values()
        adjusted = p * len(p) / np.arange(1, len(p) + 1)
        frame.loc[p.index, "q_value"] = adjusted.iloc[::-1].cummin().iloc[::-1].clip(upper=1)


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
    fig.suptitle(title + "\n2015–2023 · 每万字多 1 次数字化关键词 · 企业聚类 95% 区间")
    fig.savefig(path, dpi=210)
    plt.close(fig)


def transition_figure(table, path):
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
        ax.set_xticks(np.arange(len(MAIN)), [LABELS[c] for c in MAIN])
        ax.set_title(label)
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("同组相邻企业年度对的占比（%）")
    fig.suptitle("人数与占比的反向变化\n2016–2023 · 分类人数、份额及数字化文本均有相邻记录")
    fig.savefig(path, dpi=210)
    plt.close(fig)


def decomposition_figure(table, path):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.8), sharey="row", layout="constrained")
    for i, (family, name) in enumerate([("education", "学历"), ("occupation", "岗位")]):
        for j, (direction, label) in enumerate([("expansion", "净就业扩张"), ("contraction", "净就业收缩")]):
            ax = axes[i, j]
            data = table.loc[table.family.eq(family) & table["sample"].eq("all") &
                             table.digitization_change.eq("all") & table.employment_change.eq(direction)]
            x = np.arange(len(data))
            ax.bar(x - .18, data.scale_component / 1e4, .34, label="总量分量", color="#38649A")
            ax.bar(x + .18, data.mix_component / 1e4, .34, label="份额分量", color="#B2552F")
            ax.scatter(x, data.category_change / 1e4, s=16, marker="D", label="实际人数变化", color="#183244")
            ax.set_xticks(x, [LABELS[c] for c in data.category])
            ax.set_title(f"{name} · {label}（{data.n.iloc[0]:,} 对）")
            ax.grid(axis="y", alpha=.25)
            ax.axhline(0, color="#536570", lw=.8)
            if j == 0:
                ax.set_ylabel("相邻年度变化合计（万人）")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("分类就业变化的总量与份额分解\n2016–2023 · 同一企业相邻两期分类闭合")
    fig.savefig(path, dpi=210)
    plt.close(fig)


def run(panel, history, config, tables, figures):
    frame = panel.assign(y_bachelor_plus=panel[["y_bachelor", "y_postgraduate"]].sum(axis=1, min_count=2))
    categories = [category for _, names, _ in GROUPS.values() for category in names]
    for category in categories:
        frame[f"log1p_{category}"] = np.log1p(frame[category].astype(float))
    base = frame[["D", *LEVEL_CONTROL]]
    level_valid = base.notna().all(axis=1) & np.isfinite(base[["D", *LEVEL_NUMERIC]].astype(float)).all(axis=1)
    level_valid = (level_valid & frame.lag1_q_financial.ne("conflict")).fillna(False)

    rows, diagnostic, coverage, transitions = [], [], [], []
    for family, (question, names, quality) in GROUPS.items():
        valid = level_valid & frame[quality].ne("conflict")
        for category in names:
            share, count = get_targets(category)
            coverage.extend(coverage_summary(frame, valid, category, quality))
            pair = complete(frame.loc[valid], [share, count])
            run_twfe(pair, question, category, [share, count], "paired_level", rows)
            if category not in MAIN:
                continue
            available = complete(frame.loc[valid], [share])
            if len(available) != len(pair):
                run_twfe(available, question, category, [share], "share_available", rows)
            panel_estimates(pair, question, category, config, rows, diagnostic)
            transitions.extend(transition_table(frame, category, quality))
            run_twfe(pair.loc[pair[quality].ne("recovered")], question, category, [share, count],
                     "no_group_recovery", rows)
            if category == "y_production":
                for subgroup, selected in {
                    "nonfinancial": pair.is_financial.eq(False),
                    "manufacturing": pair.z_industry.str.startswith("C", na=False),
                }.items():
                    run_twfe(pair.loc[selected], question, category, [share, count], subgroup, rows)

        details = names[1:] if family == "education" else names
        shared = complete(frame.loc[valid], [target for category in details for target in get_targets(category)])
        for category in details:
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
    paired = estimates.loc[estimates.spec_id.isin(["paired_level", "paired_adjacent"]) &
                           estimates.category.isin(MAIN) & ~estimates.learner.eq("rf")].pivot(
        index=["category", "spec_id", "estimator", "learner", "sample_id", "n_obs", "n_firms"],
        columns="outcome_scale", values=["estimate_id", "effect_value", "effect_ci_low", "effect_ci_high"],
    )
    paired.columns = [f"{scale}_{metric}" for metric, scale in paired.columns]
    paired = paired.reset_index()
    if paired[["share_estimate_id", "log_count_estimate_id"]].isna().any().any():
        raise ValueError("Q2.3 人数和占比估计使用了不同的样本")
    paired.insert(0, "question_id", "Q2.3")
    transition = pd.DataFrame(transitions)
    decomp = decomposition(frame, level_valid)
    for name, data in {
        "q2_estimates": estimates, "q2_oof": pd.DataFrame(diagnostic), "q2_coverage": pd.DataFrame(coverage),
        "q2_pairs": paired, "q2_transitions": transition, "q2_decomposition": decomp,
    }.items():
        data.to_csv(tables / f"{name}.csv", index=False)

    coefficient_figure(estimates.loc[estimates.question_id.eq("Q2.1")], GROUPS["education"][1],
                       "数字化文本与学历人员占比及人数", figures / "q2_education.png")
    coefficient_figure(estimates.loc[estimates.question_id.eq("Q2.2")], GROUPS["occupation"][1],
                       "数字化文本与职能岗位占比及人数", figures / "q2_occupation.png")
    transition_figure(transition, figures / "q2_transitions.png")
    decomposition_figure(decomp, figures / "q2_decomposition.png")
