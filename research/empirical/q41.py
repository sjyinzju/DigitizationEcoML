"""Q4.1. Joint employment response profiles in Q3.3's held-out firms."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import forest, q33, q33_profiles
from .common import KEY, sample_info
from .q3 import GROWTH, ORANGE, SHARES, TEAL, adjust_fdr, save_plot


PRODUCTION = SHARES[-1]
OUTCOMES = (GROWTH, PRODUCTION)
GROUPS = {
    "HL": "增长高 · 生产份额下调弱",
    "HH": "增长高 · 生产份额下调强",
    "LH": "增长低 · 生产份额下调强",
    "LL": "增长低 · 生产份额下调弱",
}
PREDICTIONS = ["prediction", "score", "d_hat", "variance", "train_variance_floor"]
HOLDOUT_FILE = "q41_forest_holdout.parquet"
OOB_FILE = "q41_forest_oob.parquet"


def forest_results(panel, local):
    holdout_path, oob_path = local / HOLDOUT_FILE, local / OOB_FILE
    if holdout_path.exists() and oob_path.exists():
        print("Q4.1 reusing saved firm-level forest results", flush=True)
        return pd.read_parquet(holdout_path), pd.read_parquet(oob_path)

    try:
        founding = q33.founding_years()
        founding_source = "frozen_stock_company"
    except FileNotFoundError as error:
        print(f"Q4.1 founding snapshot unavailable ({error.filename}); using observed profile features", flush=True)
        founding = pd.DataFrame({"stock_code": panel.stock_code.iloc[:0],
                                "setup_date": pd.Series(dtype="datetime64[ns]")})
        founding_source = "snapshot_unavailable"
    data = q33_profiles.prepare_profiles(panel, founding=founding)
    heldout = q33.forest_holdout(data)
    held, train = [], []
    profile_columns = [*q33_profiles.TRAITS, "sector_detail", "province"]
    for outcome in OUTCOMES:
        training, validation, oob, _ = q33_profiles.fit_forest(data, outcome, heldout, expanded=True)
        held.append(validation[[*KEY, q33.TREATMENT, *profile_columns, *PREDICTIONS]].assign(
            outcome=outcome, founding_source=founding_source))
        train.append(pd.concat([training[KEY], oob], axis=1).assign(outcome=outcome))
    held = pd.concat(held, ignore_index=True)
    train = pd.concat(train, ignore_index=True)
    held.to_parquet(holdout_path, index=False)
    train.to_parquet(oob_path, index=False)
    return held, train


def joint_support(joint, groups, comparison):
    """Apply both forests' variance floors and common predicted-treatment ranges."""
    restricted = np.ones(len(joint), dtype=bool)
    bounds_by_outcome = []
    for outcome in OUTCOMES:
        score_data = joint[[*KEY, q33.TREATMENT, "group",
                            *[f"{field}_{outcome}" for field in PREDICTIONS]]].rename(
            columns={f"{field}_{outcome}": field for field in PREDICTIONS})
        floor = score_data.train_variance_floor.iloc[0]
        inside, bounds = q33_profiles.support(score_data, floor, groups)
        restricted &= joint.index.isin(inside.index)
        bounds_by_outcome.append(dict(comparison=comparison, outcome=outcome, variance_floor=floor,
                                      d_hat_low=bounds[0], d_hat_high=bounds[1]))
    supported = joint.loc[restricted]
    diagnostics = []
    for row in bounds_by_outcome:
        for group in groups:
            original = joint.loc[joint.group.eq(group)]
            used = supported.loc[supported.group.eq(group)]
            obs_low, obs_high = used[q33.TREATMENT].quantile([.05, .95])
            diagnostics.append(dict(row, group=group, available_rows=len(original),
                                    available_firms=original.stock_code.nunique(), **sample_info(used),
                                    observed_delta_p05=obs_low, observed_delta_p95=obs_high))
    return supported, diagnostics


def response(data, comparison, outcome, group):
    part = data.loc[data.group.eq(group)].assign(score=lambda df: df[f"score_{outcome}"])
    ok = part.stock_code.nunique() >= q33.MIN_FIRMS
    return dict(comparison=comparison, outcome=outcome, group=group,
                status="ok" if ok else "insufficient_support",
                **q33.effect(forest.score_mean(part) if ok else sample_info(part), outcome))


def plot(response_table, support, figures):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), width_ratios=[1.1, 1.75, 1.75],
                             layout="constrained")
    cells = support.loc[support.comparison.eq("joint") & support.outcome.eq(GROWTH)].set_index("group")
    ax = axes[0]
    matrix = np.array([[cells.loc[group, "n_obs"] for group in ("HL", "HH")],
                       [cells.loc[group, "n_obs"] for group in ("LL", "LH")]])
    ax.imshow(matrix, cmap="GnBu", vmin=0, vmax=matrix.max() * 1.35)
    for idx, group in enumerate(("HL", "HH", "LL", "LH")):
        cell = cells.loc[group]
        ax.text(idx % 2, idx // 2, f"{cell.n_obs:,} 条\n{cell.n_firms:,} 家",
                ha="center", va="center", fontsize=10)
    ax.set_xticks([0, 1], ["较弱", "较强"])
    ax.set_yticks([0, 1], ["较高", "较低"])
    ax.set_xlabel("生产份额预测下调响应")
    ax.set_ylabel("净增长预测响应")
    ax.set_title("共同支撑内四类覆盖")

    for ax, outcome, color in zip(axes[1:], OUTCOMES, (TEAL, ORANGE)):
        part = response_table.loc[response_table.outcome.eq(outcome) &
                                  response_table.comparison.eq("joint")].set_index("group")
        for y, group in enumerate(GROUPS):
            row = part.loc[group]
            if row.status == "ok":
                estimate = row.estimate_per_10
                ax.errorbar(estimate, y, xerr=[[estimate - row.ci_low_per_10],
                                              [row.ci_high_per_10 - estimate]],
                            fmt="o", color=color, capsize=3)
        ax.axvline(0, color=".6", lw=1)
        ax.set_yticks(range(len(GROUPS)), list(GROUPS.values()), fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
        ax.set_xlabel("就业对数增长 ×100" if outcome == GROWTH else "生产份额变化（百分点）")
        ax.set_title(q33.OUTCOME_LABEL[outcome])
    fig.suptitle("留出企业就业响应 · ΔD 相差 10 点 · 企业聚类 95% 区间")
    save_plot(fig, figures / "q4_1_profiles")


def run(panel, tables, figures, local):
    held, train = forest_results(panel, local)
    axes = held.groupby("outcome", sort=False)
    first, second = (axes.get_group(outcome) for outcome in OUTCOMES)
    common = first.merge(second[[*KEY, *PREDICTIONS]], on=KEY, suffixes=(f"_{GROWTH}", f"_{PRODUCTION}"),
                         validate="one_to_one")
    training = train.groupby("outcome", sort=False)
    boundaries, high = [], {}
    for outcome, direction in zip(OUTCOMES, (1, -1)):
        oob = training.get_group(outcome)
        cutoff = (direction * oob.prediction).median()
        high[outcome] = (direction * common[f"prediction_{outcome}"]).ge(cutoff)
        boundaries.append(dict(outcome=outcome, **sample_info(oob), median_per_10=1000 * cutoff,
                               direction=direction, holdout_rows=len(axes.get_group(outcome)),
                               holdout_firms=axes.get_group(outcome).stock_code.nunique(),
                               common_holdout_rows=len(common), common_holdout_firms=common.stock_code.nunique(),
                               founding_source=common.founding_source.iloc[0]))
    pd.DataFrame(boundaries).to_csv(tables / "q4_1_thresholds.csv", index=False)
    common["group"] = np.char.add(np.where(high[GROWTH], "H", "L"), np.where(high[PRODUCTION], "H", "L"))
    joint, diagnostics = joint_support(common, list(GROUPS), "joint")
    responses = [response(joint, "joint", outcome, group) for outcome in OUTCOMES for group in GROUPS]
    primary = []
    for outcome in OUTCOMES:
        sample = common.assign(group=np.where(high[outcome], "high", "low"))
        inside, support = joint_support(sample, ["low", "high"], outcome)
        diagnostics.extend(support)
        if inside.groupby("group").stock_code.nunique().reindex(["low", "high"], fill_value=0).min() >= q33.MIN_FIRMS:
            inside = inside.assign(score=inside[f"score_{outcome}"])
            rows = forest._score_contrast(inside, "low", "high")
            primary.extend(dict(comparison=outcome, outcome=outcome, status="ok", **q33.effect(row, outcome))
                           for row in rows)
        else:
            primary.extend(response(inside, outcome, outcome, group) for group in ("low", "high"))
            primary.append(dict(comparison=outcome, outcome=outcome, group="high-low",
                                status="insufficient_support", p_value=np.nan, **sample_info(inside)))
    primary = pd.DataFrame(primary)
    differences = primary.group.eq("high-low") & primary.p_value.notna()
    primary["family"] = "two_axes"
    primary.loc[differences, "q_value"] = adjust_fdr(primary.loc[differences].copy(), ["family"]).q_value
    response_table = pd.concat([pd.DataFrame(responses), primary], ignore_index=True)
    response_table.to_csv(tables / "q4_1_response.csv", index=False)
    support = pd.DataFrame(diagnostics)
    support.to_csv(tables / "q4_1_support.csv", index=False)
    pd.DataFrame(q33_profiles.profile(joint, "expanded", "joint")).to_csv(tables / "q4_1_profiles.csv", index=False)
    plot(response_table, support, figures)
