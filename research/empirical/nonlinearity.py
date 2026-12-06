"""Q3.1. Out-of-fold random forests, local effect curves and spline contrasts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from digitization_ecoml.modeling import company_folds, preprocessor
from .common import (HISTORY, KEY, complete, difference, learner_pipeline, linear_model,
                     metrics, ml_design, sample_info, wald)


OUTCOMES = {
    "E": "就业人数对数",
    "y_bachelor_plus_share": "本科及以上人员占比",
    "y_technical_share": "技术人员占比",
    "y_production_share": "生产人员占比",
}


def _sample(panel, outcome, relation):
    base = panel[KEY + ["D", outcome, *HISTORY]].copy()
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


def _spline(sample, outcome, controls):
    knots = sample.D.quantile([.10, .35, .65, .90]).unique()
    if len(knots) < 4:
        return {"status": "insufficient_distinct_knots"}
    basis = []
    for idx, knot in enumerate(knots[:-2], 1):
        a, b = knots[-2:]
        pos = lambda value: np.maximum(sample.D - value, 0) ** 3
        sample[f"spline_{idx}"] = (pos(knot) - pos(a) * (b - knot) / (b - a)
                                   + pos(b) * (a - knot) / (b - a)) / (b - knots[0]) ** 2
        basis.append(f"spline_{idx}")
    est, cov = linear_model(sample, outcome, ["D", *basis], controls)
    statistic, df, p = wald(est, cov, np.eye(3)[1:])
    return dict(statistic=statistic, df=df, p_value=p, status="ok",
                knots="|".join(f"{k:.6g}" for k in knots))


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
    spline = dict(info, **_spline(sample, outcome, controls))
    return curve, diagnostics, spline


def run(panel, config, tables, figures):
    curves, oof, spline = [], [], []
    for outcome in OUTCOMES:
        for relation in ("level", "change"):
            curve, diagnostics, test = _estimate(panel, outcome, relation, config)
            metadata = dict(question_id="Q3.1", outcome=outcome, relation=relation)
            curves.append(curve.assign(**metadata))
            oof.extend(dict(item, **metadata) for item in diagnostics)
            spline.append(dict(test, **metadata))
    all_curves = pd.concat(curves, ignore_index=True)
    all_curves.to_csv(tables / "q3_1_ale.csv", index=False)
    pd.DataFrame(oof).to_csv(tables / "q3_1_oof.csv", index=False)
    tests = pd.DataFrame(spline)
    valid = tests.p_value.notna()
    tests.loc[valid, "q_value"] = false_discovery_control(tests.loc[valid, "p_value"].to_numpy())
    tests.to_csv(tables / "q3_1_spline.csv", index=False)
    plot_curves(all_curves, figures)


def plot_curves(curves, figures):
    fig, axes = plt.subplots(len(OUTCOMES), 2, figsize=(11, 11), layout="constrained")
    for row, (outcome, label) in enumerate(OUTCOMES.items()):
        for col, relation in enumerate(("level", "change")):
            curve = curves.loc[curves.outcome.eq(outcome) & curves.relation.eq(relation)]
            ax = axes[row, col]
            scale = 100 if outcome != "E" else 1
            ax.fill_between(curve.midpoint, curve.fold_min * scale, curve.fold_max * scale,
                            color="#007F86", alpha=.17)
            ax.plot(curve.midpoint, curve.ale * scale, "o-", color="#007F86", markersize=3)
            ax.axhline(0, linewidth=.7, color="0.65")
            ax.set_title(f"{label} ｜ {'财年水平' if col == 0 else '相邻财年变化'}", fontsize=10)
            ax.set_ylabel("中心化 ALE（百分点）" if scale == 100 else "中心化 ALE（对数点）")
            density = ax.twinx()
            density.bar(curve.left, curve.n_obs, width=curve.right - curve.left, align="edge",
                        color="0.65", alpha=.16)
            density.set_ylim(0, curve.n_obs.max() * 4)
            density.set_yticks([])
    for ax in axes[-1, :]:
        ax.set_xlabel("数字关键词提及次数（每万字）")
    fig.suptitle("数字化与就业的样本外累积局部效应（2015–2023）\n阴影为企业折间范围，灰柱为区间样本量")
    fig.savefig(figures / "q3_1_ale.png", dpi=160)
    plt.close(fig)
