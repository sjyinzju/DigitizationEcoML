"""Q3.3. Honest continuous-treatment GRF and firm-clustered group contrasts."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, t
from sklearn.model_selection import GroupShuffleSplit

from .common import SEED, metrics, sample_info
from .q3 import SHARES, prepare_heterogeneity


PRIMARY = (SHARES[0], "prior_size")


def rscript():
    if path := os.environ.get("DIGITIZATION_RSCRIPT") or shutil.which("Rscript"):
        return path
    if os.name == "nt":
        installs = sorted(Path(os.environ["ProgramFiles"]).glob("R/R-*/bin/Rscript.exe"))
        if installs:
            return str(installs[-1])
    raise FileNotFoundError("Rscript is required for Q3.3. Set DIGITIZATION_RSCRIPT.")


def _train(sample, outcome, controls, *, treatment="D", test=None, seed=SEED, return_oob=False):
    features = sample[list(dict.fromkeys([*controls, "year"]))].copy()
    features["year"] = features.year.astype(str)
    encoded = pd.get_dummies(features, dtype=float).astype(float)
    encoded.columns = [f"feature_{idx}" for idx in range(len(encoded.columns))]
    payload = pd.concat([sample[["stock_code", treatment]].rename(columns={treatment: "D"}).reset_index(drop=True),
                         sample["change_" + outcome].reset_index(drop=True).rename("response"),
                         encoded.reset_index(drop=True)], axis=1)
    if test is None:
        _, test = next(GroupShuffleSplit(n_splits=1, test_size=.4, random_state=seed)
                       .split(payload, groups=payload.stock_code))
    payload["held_out"] = 0
    payload.loc[test, "held_out"] = 1
    script = Path(__file__).with_suffix(".R").read_text(encoding="utf-8")
    with TemporaryDirectory(prefix="digitization-forest-") as tmp:
        folder = Path(tmp)
        payload.to_csv(folder / "forest_input.csv", index=False)
        environment = {**os.environ, "DIGITIZATION_FOREST_SEED": str(seed),
                       "DIGITIZATION_FOREST_OOB": str(int(return_oob))}
        subprocess.run([rscript(), "--vanilla", "-"], input=script, text=True, check=True, cwd=folder, env=environment)
        evaluation = pd.read_csv(folder / "forest_holdout.csv")
        calibration = pd.read_csv(folder / "forest_calibration.csv")
        if return_oob:
            return test, evaluation, calibration, pd.read_csv(folder / "forest_oob.csv")
    return test, evaluation, calibration


def _score_influence(data):
    values = data.score.to_numpy()
    mean = values.mean()
    contribution = pd.Series((values - mean) / len(values), index=data.stock_code).groupby(level=0).sum()
    return mean, contribution


def _score_interval(data, estimate, influence):
    firms = len(influence)
    se = np.linalg.norm(influence) * np.sqrt(firms / (firms - 1))
    crit = t.ppf(.975, firms - 1)
    p_value = 2 * t.sf(abs(estimate) / se, firms - 1) if se else float(estimate == 0)
    return dict(sample_info(data), estimate=estimate, se=se,
                ci_low=estimate - crit * se, ci_high=estimate + crit * se, p_value=p_value)


def score_mean(data):
    return _score_interval(data, *_score_influence(data))


def score_comparison(reference, target, *, sample=None):
    """Clustered means and paired difference, including overlapping selections."""
    low, low_influence = _score_influence(reference)
    high, high_influence = _score_influence(target)
    if sample is None:
        sample = pd.concat([reference, target]).drop_duplicates(["stock_code", "year"])
    return (_score_interval(reference, low, low_influence),
            _score_interval(target, high, high_influence),
            _score_interval(sample, high - low, high_influence.subtract(low_influence, fill_value=0)))


def _score_contrast(sample, low, high):
    """Mean orthogonal scores and their difference, clustered on firm."""
    rows = score_comparison(sample.loc[sample.group.eq(low)], sample.loc[sample.group.eq(high)], sample=sample)
    for group, row in zip((low, high, f"{high}-{low}"), rows):
        yield dict(row, group=group)


def run(panel, tables, figures):
    estimates, coverage, diagnostic, calibration = [], [], [], []
    for outcome, sample, controls, groups in prepare_heterogeneity(panel):
        sample = sample.reset_index(drop=True)
        print(f"Q3.3 forest {outcome}, {len(sample)} firm-years", flush=True)
        test, predictions, cal = _train(sample, outcome, [*controls, *groups])
        meta = dict(question_id="Q3.3", outcome=outcome, validation="firm_holdout_40pct")
        for name, evaluated in [("training_cluster_oob", sample.drop(index=test)), ("heldout_firms", sample.iloc[test])]:
            calibration.append(cal.loc[cal["sample"].eq(name)].assign(**meta, **sample_info(evaluated)))
        sample = pd.concat([sample.iloc[np.sort(test)].reset_index(drop=True), predictions], axis=1)
        diagnostic.append(dict(meta, **sample_info(sample), part="D", **metrics(sample.D, sample.d_hat)))
        diagnostic.append(dict(meta, **sample_info(sample), part="Y",
                               **metrics(sample["change_" + outcome], sample.y_hat)))
        floor = sample.train_variance_floor.iloc[0]
        diagnostic.append(dict(meta, **sample_info(sample), part="support",
                               residual_variance=np.var(sample.D - sample.d_hat),
                               conditional_variance_p01=floor, weight_p99=sample.weight.abs().quantile(.99),
                               prediction_p05=sample.prediction.quantile(.05),
                               prediction_p95=sample.prediction.quantile(.95)))
        for name in groups:
            comparison = ("manufacturing", "information") if name == "prior_industry" else ("low", "high")
            if name == "prior_size":
                comparison = ("high", "low")
            reference, target = comparison
            primary = (outcome, name) == PRIMARY
            cut = sample.loc[sample[name].isin(comparison)].rename(columns={name: "group"})
            by = cut.groupby("group")
            # Restrict contrasts by X-based treatment support. Observed D is
            # summarized separately and does not select rows for score inference.
            lo = by.d_hat.quantile(.05).max()
            hi = by.d_hat.quantile(.95).min()
            in_support = cut.d_hat.between(lo, hi) & cut.variance.ge(floor)
            restricted = cut.loc[in_support]
            for group, data in cut.groupby("group"):
                retained = restricted.loc[restricted.group.eq(group)]
                coverage.append(dict(meta, moderator=name, group=group, primary=primary,
                                     **sample_info(data), observed_p05=data.D.quantile(.05),
                                     observed_p95=data.D.quantile(.95), predicted_support_low=lo,
                                     predicted_support_high=hi, retained_rows=len(retained),
                                     retained_firms=retained.stock_code.nunique()))
            for support, data in (("unrestricted", cut), ("common_predicted_support", restricted),
                                  ("outside_common_support", cut.loc[~in_support])):
                if set(data.group.unique()) != set(comparison) or data.groupby("group").stock_code.nunique().min() < 50:
                    estimates.append(dict(meta, moderator=name, support=support, primary=primary,
                                          group=f"{target}-{reference}", contrast=True,
                                          status="fewer_than_50_firms_in_at_least_one_group", **sample_info(data)))
                    continue
                for result in _score_contrast(data, reference, target):
                    estimates.append(dict(meta, moderator=name, support=support, primary=primary, **result,
                                          status="ok", contrast=result["group"] == f"{target}-{reference}"))
    result = pd.DataFrame(estimates)
    for _, indices in result.loc[result.contrast & result.p_value.notna()].groupby("support").groups.items():
        result.loc[indices, "q_value"] = false_discovery_control(result.loc[indices, "p_value"])
    for col in ["estimate", "ci_low", "ci_high"]:
        result[f"{col}_pp_per_10"] = 1000 * result[col]
    result.to_csv(tables / "q3_3_forest.csv", index=False)
    pd.DataFrame(coverage).to_csv(tables / "q3_3_forest_support.csv", index=False)
    pd.DataFrame(diagnostic).to_csv(tables / "q3_3_forest_oob.csv", index=False)
    calibration = pd.concat(calibration, ignore_index=True)
    for _, idx in calibration.groupby(["sample", "term"]).groups.items():
        calibration.loc[idx, "q_value_one_sided"] = false_discovery_control(calibration.loc[idx, "p_value_one_sided"])
    calibration.to_csv(tables / "q3_3_forest_calibration.csv", index=False)
    plot_contrasts(result, figures)


def plot_contrasts(result, figures):
    contrasts = result.loc[result.contrast & result.support.eq("common_predicted_support")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (outcome, group) in zip(axs, contrasts.groupby("outcome", sort=False)):
        center = group.estimate.to_numpy() * 1000
        error = np.array([group.estimate - group.ci_low, group.ci_high - group.estimate]) * 1000
        ax.errorbar(center, np.arange(len(group)), xerr=error, fmt="o", color="#007F86", capsize=3)
        ax.axvline(0, color="0.6", lw=.8)
        labels = group.moderator.map({"prior_industry": "信息软件业－制造业", "prior_size": "基期资产规模小－大",
                                     "prior_capital": "基期资本密集度高－低", "prior_skill": "基期人员占比高－低"})
        ax.set_yticks(np.arange(len(group)), [f"{label}（{n:,} 条）" if ok else f"{label}（支撑不足）"
                                             for label, n, ok in zip(labels, group.n_obs, group.status.eq("ok"))])
        ax.set_title("技术人员占比" if "technical" in outcome else "本科及以上人员占比")
        ax.set_xlabel("当年综合指数 +10 点的斜率差（百分点）")
    fig.suptitle("留出企业中的就业结构组间斜率差（2016–2023）\n共同支撑样本，企业聚类 95% 置信区间")
    fig.savefig(figures / "q3_3_forest.png", dpi=160)
    plt.close(fig)
