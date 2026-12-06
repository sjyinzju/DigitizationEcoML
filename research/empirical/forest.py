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

from .common import metrics, sample_info
from .q3 import prepare_heterogeneity


def rscript():
    if path := os.environ.get("DIGITIZATION_RSCRIPT") or shutil.which("Rscript"):
        return path
    if os.name == "nt":
        installs = sorted(Path(os.environ["ProgramFiles"]).glob("R/R-*/bin/Rscript.exe"))
        if installs:
            return str(installs[-1])
    raise FileNotFoundError("Rscript is required for Q3.3. Set DIGITIZATION_RSCRIPT.")


def _train(sample, outcome, controls):
    features = sample[list(dict.fromkeys([*controls, "year"]))].copy()
    features["year"] = features.year.astype(str)
    encoded = pd.get_dummies(features, dtype=float).astype(float)
    encoded.columns = [f"feature_{idx}" for idx in range(len(encoded.columns))]
    payload = pd.concat([sample[["stock_code", "D"]].reset_index(drop=True),
                         sample["change_" + outcome].reset_index(drop=True).rename("response"),
                         encoded.reset_index(drop=True)], axis=1)
    script = Path(__file__).with_suffix(".R").read_text(encoding="utf-8")
    with TemporaryDirectory(prefix="digitization-forest-") as tmp:
        folder = Path(tmp)
        payload.to_csv(folder / "forest_input.csv", index=False)
        subprocess.run([rscript(), "--vanilla", "-"], input=script, text=True, check=True, cwd=folder)
        return pd.read_csv(folder / "forest_oob.csv"), pd.read_csv(folder / "forest_calibration.csv")


def _score_contrast(sample, low, high):
    """Mean orthogonal scores and their difference, clustered on firm."""
    rows, contributions = [], []
    for group in (low, high):
        data = sample.loc[sample.group.eq(group)]
        values = data.score.to_numpy()
        mean = values.mean()
        contribution = pd.Series((values - mean) / len(values), index=data.stock_code).groupby(level=0).sum()
        contributions.append(contribution)
        rows.append((group, mean, contribution, data))
    rows.append((f"{high}-{low}", rows[1][1] - rows[0][1],
                 contributions[1].subtract(contributions[0], fill_value=0), sample))
    for group, estimate, influence, data in rows:
        g = len(influence)
        se = np.linalg.norm(influence) * np.sqrt(g / (g - 1))
        crit = t.ppf(.975, g - 1)
        yield dict(sample_info(data), group=group, estimate=estimate, se=se,
                   ci_low=estimate - crit * se, ci_high=estimate + crit * se,
                   p_value=2 * t.sf(abs(estimate) / se, g - 1))


def run(panel, tables, figures):
    estimates, coverage, diagnostic, calibration = [], [], [], []
    for outcome, sample, controls, groups in prepare_heterogeneity(panel):
        sample = sample.reset_index(drop=True)
        print(f"Q3.3 forest {outcome}, {len(sample)} firm-years", flush=True)
        oob, cal = _train(sample, outcome, [*controls, *groups])
        sample = pd.concat([sample, oob], axis=1)
        meta = dict(question_id="Q3.3", outcome=outcome)
        calibration.append(cal.assign(**meta, **sample_info(sample)))
        diagnostic.append(dict(meta, **sample_info(sample), part="D", **metrics(sample.D, sample.d_hat)))
        diagnostic.append(dict(meta, **sample_info(sample), part="Y",
                               **metrics(sample["change_" + outcome], sample.y_hat)))
        floor = sample.variance.quantile(.01)
        diagnostic.append(dict(meta, **sample_info(sample), part="support",
                               residual_variance=np.var(sample.D - sample.d_hat),
                               conditional_variance_p01=floor, weight_p99=sample.weight.abs().quantile(.99),
                               prediction_p05=sample.prediction.quantile(.05),
                               prediction_p95=sample.prediction.quantile(.95)))
        for name in groups:
            low, high = ("manufacturing", "information") if name == "prior_industry" else ("low", "high")
            cut = sample.loc[sample[name].isin([low, high])].rename(columns={name: "group"})
            by = cut.groupby("group")
            # Restrict contrasts by X-based treatment support. Observed D is
            # summarized separately and does not select rows for score inference.
            lo = by.d_hat.quantile(.05).max()
            hi = by.d_hat.quantile(.95).min()
            restricted = cut.loc[cut.d_hat.between(lo, hi) & cut.variance.ge(floor)]
            for group, data in cut.groupby("group"):
                retained = restricted.loc[restricted.group.eq(group)]
                coverage.append(dict(meta, moderator=name, group=group,
                                     **sample_info(data), observed_p05=data.D.quantile(.05),
                                     observed_p95=data.D.quantile(.95), predicted_support_low=lo,
                                     predicted_support_high=hi, retained_rows=len(retained),
                                     retained_firms=retained.stock_code.nunique()))
            for support, data in (("unrestricted", cut), ("common_predicted_support", restricted)):
                if set(data.group.unique()) != {low, high} or data.groupby("group").stock_code.nunique().min() < 50:
                    continue
                for result in _score_contrast(data, low, high):
                    estimates.append(dict(meta, moderator=name, support=support, **result,
                                          contrast=result["group"] == f"{high}-{low}"))
    result = pd.DataFrame(estimates)
    for _, indices in result.loc[result.contrast].groupby("support").groups.items():
        result.loc[indices, "q_value"] = false_discovery_control(result.loc[indices, "p_value"])
    result.to_csv(tables / "q3_3_forest.csv", index=False)
    pd.DataFrame(coverage).to_csv(tables / "q3_3_forest_support.csv", index=False)
    pd.DataFrame(diagnostic).to_csv(tables / "q3_3_forest_oob.csv", index=False)
    pd.concat(calibration, ignore_index=True).to_csv(tables / "q3_3_forest_calibration.csv", index=False)
    plot_contrasts(result, figures)


def plot_contrasts(result, figures):
    contrasts = result.loc[result.contrast & result.support.eq("common_predicted_support")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (outcome, group) in zip(axs, contrasts.groupby("outcome", sort=False)):
        center = group.estimate.to_numpy() * 100
        error = np.array([group.estimate - group.ci_low, group.ci_high - group.estimate]) * 100
        ax.errorbar(center, np.arange(len(group)), xerr=error, fmt="o", color="#007F86", capsize=3)
        ax.axvline(0, color="0.6", lw=.8)
        labels = group.moderator.map({"prior_industry": "信息软件业－制造业", "prior_size": "基期资产规模",
                                     "prior_capital": "基期资本密集度", "prior_skill": "基期岗位或学历占比"})
        ax.set_yticks(np.arange(len(group)), labels)
        ax.set_title("技术人员占比" if "technical" in outcome else "本科及以上人员占比")
        ax.set_xlabel("每万字多提及一次的斜率差（百分点）")
    fig.suptitle("诚实因果森林的组间斜率差（2016–2023）\n共同支撑样本。连续特征比较高组与低组，区间为企业聚类 95% 置信区间")
    fig.savefig(figures / "q3_3_forest.png", dpi=160)
    plt.close(fig)
