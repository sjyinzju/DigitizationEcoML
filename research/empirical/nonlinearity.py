"""Q3.1. Out-of-fold random forests, local effect curves and spline contrasts."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, t
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from digitization_ecoml.modeling import company_folds, preprocessor
from .common import (HISTORY, KEY, SEED, complete, difference, learner_pipeline, linear_model,
                     metrics, ml_design, sample_info, wald)


OUTCOMES = {
    "E": "就业人数对数",
    "y_bachelor_plus_share": "本科及以上人员占比",
    "y_technical_share": "技术人员占比",
    "y_production_share": "生产人员占比",
}
MEASURES = {"D": (10, "10 index points"), "D_text": (1, "1 mention per 10,000 Chinese characters"),
            "x_tech_breadth": (1, "1 technology category"), "asset_pp": (10, "10 percentage points")}
REGIONS = ("low", "middle", "high")


def _sample(panel, outcome, relation, treatment="D"):
    base = panel[KEY + ["D", outcome, *HISTORY]].copy()
    if treatment != "D":
        raw = panel.x_digital_asset_share * 100 if treatment == "asset_pp" else panel[treatment]
        base["D"] = raw.where(base.D.notna())
    quality = {"y_bachelor_plus_share": "q_education", "y_technical_share": "q_occupation",
               "y_production_share": "q_occupation"}.get(outcome)
    if quality:
        base.loc[panel[quality].eq("conflict"), outcome] = np.nan
    if relation == "change":
        sample = difference(base, outcome, "D", HISTORY)
        controls = HISTORY + ["prev_" + c for c in HISTORY]
    else:
        sample = complete(base, [outcome, "D", *HISTORY])
        controls = HISTORY
    return sample, controls


def _spline_basis(values, knots):
    a, b = knots[-2:]
    hinge = np.maximum(np.asarray(values)[:, None] - knots, 0) ** 3
    return (hinge[:, :2] - hinge[:, [-2]] * (b - knots[:2]) / (b - a)
            + hinge[:, [-1]] * (a - knots[:2]) / (b - a)) / (b - knots[0]) ** 2


def _spline(sample, outcome, controls, effects, scale_x):
    knots = sample.D.quantile([.10, .35, .65, .90]).unique()
    if len(knots) < 4:
        return {"status": "insufficient_distinct_knots", **sample_info(sample)}, []
    basis = ["spline_1", "spline_2"]
    work = sample.assign(**dict(zip(basis, _spline_basis(sample.D, knots).T)))
    est, cov = linear_model(work, outcome, ["D", *basis], controls, effects)
    if any(row["status"] != "ok" for row in est):
        return {"status": "nonidentified_basis", **sample_info(sample)}, []
    statistic, df, p = wald(est, cov, np.eye(3)[1:])
    info = {key: est[0][key] for key in ("n_obs", "n_firms", "year_min", "year_max", "n_singleton", "sample_hash")}
    edges = sample.D.quantile([.05, .35, .65, .95]).to_numpy()
    basis_endpoints = np.column_stack([edges, _spline_basis(edges, knots)])
    betas = np.array([row["estimate"] for row in est])
    critical = t.ppf(.975, info["n_firms"] - 1)
    slopes = []
    for region, left, right, contrast in zip(REGIONS, edges, edges[1:], np.diff(basis_endpoints, axis=0)):
        local = sample.loc[sample.D.between(left, right)]
        if right > left:
            vector = contrast / (right - left) * scale_x
            estimate = vector @ betas
            se = np.sqrt(max(0, vector @ cov @ vector))
            slopes.append(dict(region=region, left=left, right=right, n_obs=len(local),
                               n_firms=local.stock_code.nunique(), estimate=estimate,
                               ci_low=estimate - critical * se, ci_high=estimate + critical * se))
    return dict(info, statistic=statistic, df=df, p_value=p, status="ok",
                knots="|".join(f"{k:.6g}" for k in knots)), slopes


def _ale(model, x, test, edges, groups, fold):
    eligible = test[(x.D.iloc[test] >= edges[0]) & (x.D.iloc[test] <= edges[-1])]
    group = np.clip(np.searchsorted(edges, x.D.iloc[eligible], side="right") - 1,
                    0, len(edges) - 2)
    low, high = x.iloc[eligible].copy(), x.iloc[eligible].copy()
    low["D"], high["D"] = edges[group], edges[group + 1]
    return pd.DataFrame(dict(bin=group, fold=fold, cluster=groups[eligible],
                             local_effect=model.predict(high) - model.predict(low)))


def _center(edges, moments):
    count = moments["size"].to_numpy()
    delta = moments["mean"].to_numpy()
    mid = np.cumsum(delta) - delta / 2
    return pd.DataFrame(dict(left=edges[:-1], right=edges[1:], midpoint=(edges[:-1] + edges[1:]) / 2,
                             n_obs=count, ale=mid - np.average(mid, weights=count), delta=delta))


def _cluster_draws(local, n_bins):
    """Resample firms' complete vectors of held-out local predictions."""
    cluster, firms = pd.factorize(local.cluster)
    bins = local.bin.to_numpy()
    counts = np.zeros((len(firms), n_bins))
    sums = np.zeros_like(counts)
    np.add.at(counts, (cluster, bins), 1)
    np.add.at(sums, (cluster, bins), local.local_effect)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(firms), np.full(len(firms), 1 / len(firms)), size=399)
    bootstrap_counts = weights @ counts
    delta = (weights @ sums) / bootstrap_counts
    midpoint = np.cumsum(delta, axis=1) - delta / 2
    center = (midpoint * bootstrap_counts).sum(axis=1) / bootstrap_counts.sum(axis=1)
    return midpoint - center[:, None], delta


def _estimate(panel, outcome, relation, config):
    sample, controls = _sample(panel, outcome, relation)
    x = ml_design(sample, controls)
    x["D"] = sample.D.astype(float)
    y = sample[outcome].to_numpy(dtype=float)
    groups = sample.stock_code.to_numpy()
    edges = np.unique(np.quantile(sample.D, np.linspace(.05, .95, 13)))
    local, diagnostics = [], []
    predictions = {m: np.empty(len(sample)) for m in ("linear", "rf_controls", "rf_digitization")}
    for fold, (train, test) in enumerate(company_folds(sample[KEY], config), 1):
        for method, prediction in predictions.items():
            features = x.drop(columns="D") if method == "rf_controls" else x
            if method == "linear":
                graph = preprocessor(features, config, "dml", treatment="D")
                model = make_pipeline(graph, LinearRegression())
            else:
                model = learner_pipeline(features, config, "rf", treatment="D")
            model.fit(features.iloc[train], y[train])
            prediction[test] = model.predict(features.iloc[test])
            diagnostics.append(dict(fold=fold, model=method, n_obs=len(test),
                                    n_firms=len(set(groups[test])), **metrics(y[test], prediction[test])))
            if method == "rf_digitization":
                local.append(_ale(model, x, test, edges, groups, fold))
        print(f"Q3.1 {outcome} {relation} fold {fold}/5", flush=True)
    info = sample_info(sample)
    for method, prediction in predictions.items():
        diagnostics.append(dict(fold="all", model=method, **info, **metrics(y, prediction)))
    curve_input = pd.concat(local, ignore_index=True)
    bins = np.arange(len(edges) - 1)
    grouped = curve_input.groupby("bin")
    curve = _center(edges, grouped.local_effect.agg(["mean", "size"]).reindex(bins))
    curve["n_firms"] = grouped.cluster.nunique().reindex(bins).to_numpy()
    fold_curves = []
    for fold, rows in curve_input.groupby("fold"):
        moments = rows.groupby("bin").local_effect.agg(["mean", "size"]).reindex(bins)
        fold_curves.append(_center(edges, moments).assign(fold=fold))
    stability = pd.concat(fold_curves).groupby(level=0).ale.agg(["min", "max"])
    curve[["fold_min", "fold_max"]] = stability
    draws, delta_draws = _cluster_draws(curve_input, len(bins))
    se = draws.std(axis=0, ddof=1)
    deviations = (draws - curve.ale.to_numpy()) / np.where(se > 0, se, 1)
    width = np.quantile(np.max(np.abs(deviations), axis=1), .95) * se
    curve["ci_low"], curve["ci_high"] = curve.ale - width, curve.ale + width
    slopes = []
    for region, selection in zip(REGIONS, np.array_split(bins, 3)):
        left, right = edges[selection[0]], edges[selection[-1] + 1]
        scale = 10 / (right - left)
        lo, hi = np.quantile(delta_draws[:, selection].sum(axis=1) * scale, [.025, .975])
        local_region = curve_input.loc[curve_input.bin.isin(selection)]
        slopes.append(dict(region=region, left=left, right=right, n_obs=len(local_region),
                           n_firms=local_region.cluster.nunique(), estimate=curve.delta.iloc[selection].sum() * scale,
                           ci_low=lo, ci_high=hi))
    return curve, diagnostics, slopes


def _outcome_results(task, *, panel, config):
    outcome, relation = task
    curve, diagnostics, ale_slopes = _estimate(panel, outcome, relation, config)
    metadata = dict(question_id="Q3.1", outcome=outcome, relation=relation)
    unit_y = "log points" if outcome == "E" else "percentage points"
    spline = []
    slopes = [dict(row, **metadata, measure="D", method="oof_rf_ale", treatment_unit=MEASURES["D"][1],
                   outcome_unit=unit_y) for row in _scale_rows(ale_slopes, outcome)]
    for measure, (scale_x, unit_x) in MEASURES.items():
        sample, controls = _sample(panel, outcome, relation, measure)
        for method, effects in [("year_spline", ("year",)), ("firm_year_spline", ("stock_code", "year"))]:
            test, local_slopes = _spline(sample, outcome, controls, effects, scale_x)
            model = dict(metadata, measure=measure, method=method, treatment_unit=unit_x, outcome_unit=unit_y)
            spline.append(dict(test, **model))
            slopes.extend(dict(row, **model) for row in _scale_rows(local_slopes, outcome))
    return curve.assign(**metadata), [dict(item, **metadata) for item in diagnostics], spline, slopes


def run(panel, config, tables, figures):
    tasks = [(outcome, relation) for outcome in OUTCOMES for relation in ("level", "change")]
    run_outcome = partial(_outcome_results, panel=panel, config=config)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_outcome, tasks))
    curves, oof, spline, slopes = zip(*results)
    all_curves = pd.concat(curves, ignore_index=True)
    all_curves.to_csv(tables / "q3_1_ale.csv", index=False)
    pd.DataFrame([row for group in oof for row in group]).to_csv(tables / "q3_1_oof.csv", index=False)
    tests = pd.DataFrame([row for group in spline for row in group])
    tests["q_value"] = np.nan
    for _, group in tests.loc[tests.p_value.notna()].groupby(tests.measure.eq("D")):
        tests.loc[group.index, "q_value"] = false_discovery_control(group.p_value.to_numpy())
    tests.to_csv(tables / "q3_1_spline.csv", index=False)
    pd.DataFrame([row for group in slopes for row in group]).to_csv(tables / "q3_1_slopes.csv", index=False)
    plot_curves(all_curves, figures)


def _scale_rows(rows, outcome):
    factor = 1 if outcome == "E" else 100
    return [dict(row, **{c: row[c] * factor for c in ("estimate", "ci_low", "ci_high")}) for row in rows]


def plot_curves(curves, figures):
    fig, axes = plt.subplots(len(OUTCOMES), 2, figsize=(11, 11), layout="constrained")
    for row, (outcome, label) in enumerate(OUTCOMES.items()):
        for col, relation in enumerate(("level", "change")):
            curve = curves.loc[curves.outcome.eq(outcome) & curves.relation.eq(relation)]
            ax = axes[row, col]
            scale = 100 if outcome != "E" else 1
            ax.fill_between(curve.midpoint, curve.ci_low * scale, curve.ci_high * scale,
                            color="#007F86", alpha=.17)
            ax.plot(curve.midpoint, curve.fold_min * scale, ":", color="#536570", linewidth=.8)
            ax.plot(curve.midpoint, curve.fold_max * scale, ":", color="#536570", linewidth=.8)
            ax.plot(curve.midpoint, curve.ale * scale, "o-", color="#007F86", markersize=3)
            ax.axhline(0, linewidth=.7, color="0.65")
            period = "财年水平" if col == 0 else "相邻财年变化"
            ax.set_title(f"{label} ｜ {period}（图示 {curve.n_obs.sum():,} 条）", fontsize=10)
            ax.set_ylabel("中心化 ALE（百分点）" if scale == 100 else "中心化 ALE（对数点）")
            density = ax.twinx()
            width = curve.right - curve.left
            per_point = curve.n_obs / width
            density.bar(curve.left, per_point, width=width, align="edge",
                        color="0.65", alpha=.16)
            density.set_ylim(0, per_point.max() * 4)
            density.set_yticks([])
    axes[-1, 0].set_xlabel("综合数字化指数（点）")
    axes[-1, 1].set_xlabel("综合数字化指数年度变化（点）")
    fig.suptitle("综合数字化与就业的累积局部效应（A 股，2015–2023）\n阴影为企业重抽样 95% 同时带，虚线为留出折间范围，灰柱为每指数点样本密度")
    fig.savefig(figures / "q3_1_ale.png", dpi=160)
    plt.close(fig)
