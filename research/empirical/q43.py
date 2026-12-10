"""Q4.3. Compare equally sized employment service lists on held-out outcomes."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import forest, q33, q41, q42
from .common import KEY, firm_resamples, sample_info
from .q3 import GROWTH, ORANGE, TEAL, save_plot


QUOTAS = (.05, .10, .20, .30, .50)
MAIN_QUOTA = .20
RISK_RULES = {"S1": ("size", False), "S2": ("initial_digital", True), "S3": ("historical_growth", True),
              "S4": ("prediction", False), "S5": ("loss_prediction", False)}
RISK_LABELS = dict(zip(("S0", *RISK_RULES), ("随机", "期初总用工", "低期初数字化", "历史低增长",
                                          "收缩概率", "净减员人数")))
RESPONSE_RULES = {"size": ("prior_assets", True), "digital": ("prior_D", True),
                  "profit": ("lag1_z_roa", True), "forest": ("prediction", False)}
RESPONSE_LABELS = dict(zip(("random", *RESPONSE_RULES), ("随机", "小资产规模", "低数字化", "低盈利", "森林响应")))
RISK_TOTALS = ["risk", "loss", "verified", "loss_over_5pct", "loss_over_10pct"]
RISK_COMPARISONS = [(rule, base) for rule in ("S4", "S5") for base in ("S0", "S1", "S2", "S3")] + [("S5", "S4")]
RISK_METRICS = ["risk_coverage", "loss_coverage", "precision", "risk_covered", "loss_covered"]


def ranked_indices(frame, field, ascending):
    return frame.sort_values([field, "stock_code"], ascending=[ascending, True], na_position="last").index


def quota_count(quota, n):
    return int(np.floor(quota * n))


def select_weights(weights, count):
    """Take the first count observations in rank order, including bootstrap copies."""
    preceding = weights.cumsum() - weights
    return np.minimum(weights, np.maximum(count - preceding, 0))


def risk_blocks(sample):
    blocks = {}
    for year, indices in sample.groupby("year").indices.items():
        data = sample.iloc[indices].reset_index(drop=True)
        actual = data.assign(risk=data.observed.fillna(0), loss=data.loss_actual.fillna(0),
                             verified=data.observed.notna(),
                             loss_over_5pct=data.loss_actual.gt(.05 * data.prior_count),
                             loss_over_10pct=data.loss_actual.gt(.10 * data.prior_count))
        orders = {strategy: ranked_indices(data, *rule).to_numpy() for strategy, rule in RISK_RULES.items()}
        blocks[year] = (indices, actual[RISK_TOTALS].to_numpy(dtype=float), orders)
    return blocks


def risk_totals(blocks, quota, multiplicities):
    """Create annual totals, then pool numerators and denominators across years."""
    totals = {}
    for year, (indices, actual, orders) in blocks.items():
        weights = multiplicities[indices]
        n = weights.sum()
        count = quota_count(quota, n)
        population = weights @ actual
        totals[year] = {"S0": np.r_[n, count, population, population * count / n]}
        for strategy, order in orders.items():
            selected = select_weights(weights[order], count)
            totals[year][strategy] = np.r_[n, count, population, selected @ actual[order]]
    totals["pooled"] = {strategy: sum(part[strategy] for part in totals.values()) for strategy in RISK_LABELS}
    return totals


def risk_measures(values, random):
    n, served = values[:2]
    risk, loss, verified, severe_05, severe_10 = values[2:7]
    hit, covered, verified_served, hit_05, hit_10 = values[7:]
    return dict(n_candidates=n, n_served=served, n_verified=verified, n_verified_served=verified_served,
                n_risk=risk, total_loss=loss, risk_covered=hit, loss_covered=covered,
                risk_coverage=hit / risk if risk else np.nan, loss_coverage=covered / loss if loss else np.nan,
                precision=hit / served if served else np.nan,
                risk_lift_vs_random=hit / random[7] if random[7] else np.nan,
                loss_lift_vs_random=covered / random[8] if random[8] else np.nan,
                loss_over_5pct_count=severe_05, loss_over_10pct_count=severe_10,
                loss_over_5pct_coverage=hit_05 / severe_05 if severe_05 else np.nan,
                loss_over_10pct_coverage=hit_10 / severe_10 if severe_10 else np.nan)


def risk_differences(totals):
    differences = {}
    for year, rules in totals.items():
        measures = {rule: risk_measures(values, rules["S0"]) for rule, values in rules.items()}
        for target, base in RISK_COMPARISONS:
            for metric in RISK_METRICS:
                differences[year, target, base, metric] = measures[target][metric] - measures[base][metric]
    return differences


def risk_experiment(predictions, draws):
    coverage, contrasts = [], []
    for family in ("total", "production"):
        risk = predictions.loc[predictions.task.eq(f"{family}_risk")]
        loss = predictions.loc[predictions.task.eq(f"{family}_loss"), [*KEY, "prediction", "observed"]]
        data = risk.merge(loss.rename(columns={"prediction": "loss_prediction", "observed": "loss_actual"}),
                          on=KEY, validate="one_to_one")
        verified = data.loc[data.observed.notna() & data.loss_actual.notna()].reset_index(drop=True)
        for scope, sample, quotas in (("verifiable", verified, QUOTAS), ("full_list", data, (MAIN_QUOTA,))):
            weights = np.ones(len(sample), dtype=int)
            blocks = risk_blocks(sample)
            for quota in quotas:
                totals = risk_totals(blocks, quota, weights)
                for year, strategies in totals.items():
                    cohort = sample if year == "pooled" else sample.loc[sample.year.eq(year)]
                    for strategy, values in strategies.items():
                        coverage.append(dict(task=family, scope=scope, year=year, quota=quota,
                                             strategy=strategy, **sample_info(cohort),
                                             **risk_measures(values, strategies["S0"])))
            if scope == "verifiable":
                point = risk_differences(risk_totals(blocks, MAIN_QUOTA, weights))
                reps = [list(risk_differences(risk_totals(blocks, MAIN_QUOTA, counts)).values())
                        for counts in firm_resamples(sample.stock_code, draws)]
                intervals = np.quantile(reps, [.025, .975], axis=0).T
                for (key, change), (lower, upper) in zip(point.items(), intervals):
                    year, target, base, metric = key
                    contrasts.append(dict(task=family, year=year, quota=MAIN_QUOTA, target=target,
                                          reference=base, metric=metric, difference=change,
                                          ci_low=lower, ci_high=upper))
    return pd.DataFrame(coverage), pd.DataFrame(contrasts)


def select_response(data, quota):
    selected = {rule: [] for rule in RESPONSE_RULES}
    for _, part in data.groupby("year", sort=True):
        n = quota_count(quota, len(part))
        for rule, definition in RESPONSE_RULES.items():
            selected[rule].extend(ranked_indices(part, *definition)[:n])
    return {rule: data.index.isin(indices) for rule, indices in selected.items()}


def response_support(holdout):
    growth = holdout.loc[holdout.outcome.eq(GROWTH)]
    candidates = growth.dropna(subset=[field for field, _ in RESPONSE_RULES.values()])
    floor = candidates.train_variance_floor.iloc[0]
    eligible = candidates.loc[candidates.variance.ge(floor)]
    groups = []
    for rule, mask in select_response(eligible, MAIN_QUOTA).items():
        for name, data in (("selected", eligible.loc[mask]), ("remaining", eligible.loc[~mask])):
            low, high = data.d_hat.quantile([.05, .95])
            groups.append(dict(rule=rule, group=name, d_hat_p05=low, d_hat_p95=high, **sample_info(data)))
    support = pd.DataFrame(groups)
    low, high = support.d_hat_p05.max(), support.d_hat_p95.min()
    sample = eligible.loc[eligible.d_hat.between(low, high)].copy()
    support = support.assign(available_rows=len(growth), rows_with_all_rules=len(candidates),
                             rows_above_variance_floor=len(eligible), variance_floor=floor,
                             common_d_hat_low=low, common_d_hat_high=high, common_rows=len(sample),
                             common_firms=sample.stock_code.nunique(),
                             observed_delta_p05=sample[q33.TREATMENT].quantile(.05),
                             observed_delta_p95=sample[q33.TREATMENT].quantile(.95))
    return sample, support


def response_experiment(holdout):
    sample, support = response_support(holdout)
    rows, counts = [], []
    population = forest.score_mean(sample)
    for quota in QUOTAS:
        selection = select_response(sample, quota)
        annual_slots = sample.groupby("year").size().map(lambda n: quota_count(quota, n))
        meta = dict(quota=quota, base_rows=len(sample), base_firms=sample.stock_code.nunique(),
                    actual_fraction=annual_slots.sum() / len(sample), outcome=GROWTH)
        rows.append(dict(meta, rule="random", component="selected", status="ok", **q33.effect(population, GROWTH)))
        selected_frames = {rule: sample.loc[mask] for rule, mask in selection.items()}
        for rule, mask in selection.items():
            picked, rest = selected_frames[rule], sample.loc[~mask]
            for year, part in sample.groupby("year"):
                target = picked.loc[picked.year.eq(year)]
                counts.append(dict(quota=quota, year=year, rule=rule, eligible_rows=len(part),
                                   selected_rows=len(target), selected_firms=target.stock_code.nunique()))
            for group, group_data in (("selected", picked), ("remaining", rest)):
                enough = group_data.stock_code.nunique() >= q33.MIN_FIRMS
                result = forest.score_mean(group_data) if enough else sample_info(group_data)
                low, high = group_data.d_hat.quantile([.05, .95])
                rows.append(dict(meta, rule=rule, component=group, status="ok" if enough else "insufficient_support",
                                 d_hat_p05=low, d_hat_p95=high, **q33.effect(result, GROWTH)))
            rows.append(response_contrast(meta, rule, "selected_minus_remaining", rest, picked))
        for baseline, data in {"random": sample, **selected_frames}.items():
            if baseline != "forest":
                rows.append(response_contrast(meta, "forest", "forest_minus_rule", data, selected_frames["forest"],
                                              reference_rule=baseline))
    return pd.DataFrame(rows), support, pd.DataFrame(counts)


def response_contrast(meta, rule, component, reference, target, **extra):
    enough = min(reference.stock_code.nunique(), target.stock_code.nunique()) >= q33.MIN_FIRMS
    low = max(reference.d_hat.quantile(.05), target.d_hat.quantile(.05))
    high = min(reference.d_hat.quantile(.95), target.d_hat.quantile(.95))
    comparable = enough and low <= high
    if comparable:
        _, _, result = forest.score_comparison(reference, target)
    else:
        result = sample_info(pd.concat([reference, target]).drop_duplicates(KEY))
    return dict(meta, rule=rule, component=component, status="ok" if comparable else "insufficient_support",
                d_hat_overlap_low=low, d_hat_overlap_high=high, **extra, **q33.effect(result, GROWTH))


def plot_risk(coverage, figures):
    colors = [".5", "#385F8B", "#968154", "#927098", TEAL, ORANGE]
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 6.2), layout="constrained", sharex=True, sharey=True)
    data = coverage.loc[coverage.scope.eq("verifiable") & coverage.year.eq("pooled")]
    for row, (task, label) in enumerate((("total", "总就业"), ("production", "生产岗位"))):
        for col, (metric, title) in enumerate((("risk_coverage", "风险企业覆盖率"), ("loss_coverage", "净减员人数覆盖率"))):
            ax = axes[row, col]
            for (rule, caption), color in zip(RISK_LABELS.items(), colors):
                curve = data.loc[data.task.eq(task) & data.strategy.eq(rule)].sort_values("quota")
                ax.plot(100 * curve.quota, 100 * curve[metric], color=color, label=caption,
                        ls="--" if rule == "S0" else "-", marker="o", ms=3, lw=1.9 if rule in ("S4", "S5") else 1.)
            ax.axvline(20, color=".85", lw=.8)
            ax.set_title(f"{label} · {title}")
            ax.set_xticks([5, 10, 20, 30, 50])
            if row == 1:
                ax.set_xlabel("每年服务企业比例（%）")
            ax.grid(alpha=.17)
    fig.supylabel("实际覆盖（%）")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=6, frameon=False, fontsize=9)
    fig.suptitle("有限服务额度下的就业保障识别 · 2022—2023 年")
    save_plot(fig, figures / "q4_3_risk_coverage")


def plot_response(table, figures):
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.1), layout="constrained")
    main = table.loc[table.quota.eq(MAIN_QUOTA) & table.component.eq("selected")].set_index("rule")
    axes[0].axvline(0, color=".6", lw=1)
    for y, rule in enumerate(RESPONSE_LABELS):
        row = main.loc[rule]
        if row.status == "ok":
            point = row.estimate_per_10
            axes[0].errorbar(point, y, xerr=[[point - row.ci_low_per_10], [row.ci_high_per_10 - point]],
                             color=TEAL if rule == "forest" else "#586679", fmt="o", capsize=3)
    axes[0].set(yticks=range(len(RESPONSE_LABELS)), yticklabels=list(RESPONSE_LABELS.values()),
                xlabel="所选企业就业对数增长 ×100", title="20% 服务额度 · 95% 区间")
    axes[0].invert_yaxis()
    for (rule, label), color in zip(RESPONSE_LABELS.items(), (".5", "#385F8B", "#968154", "#927098", TEAL)):
        curve = table.loc[table.rule.eq(rule) & table.component.eq("selected")]
        axes[1].plot(100 * curve.quota, curve.estimate_per_10, label=label,
                     color=color, ls="--" if rule == "random" else "-", marker="o", ms=3)
    axes[1].set(xlabel="每年服务企业比例（%）", ylabel="所选企业就业对数增长 ×100",
                xticks=[5, 10, 20, 30, 50], title="各额度下的平均响应")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(alpha=.19)
    fig.suptitle("就业扩张关联识别 · 留出企业中 ΔD 相差 10 点")
    save_plot(fig, figures / "q4_3_response_ranking")


def run(config, tables, figures, local):
    predictions = pd.read_parquet(local / q42.PREDICTION_FILE)
    holdout = pd.read_parquet(local / q41.HOLDOUT_FILE)
    coverage, contrasts = risk_experiment(predictions, config["q4_forecast"]["bootstrap_draws"])
    ranking, support, counts = response_experiment(holdout)
    coverage.to_csv(tables / "q4_3_risk_coverage.csv", index=False)
    contrasts.to_csv(tables / "q4_3_risk_differences.csv", index=False)
    ranking.to_csv(tables / "q4_3_response_ranking.csv", index=False)
    support.to_csv(tables / "q4_3_response_support.csv", index=False)
    counts.to_csv(tables / "q4_3_response_annual_lists.csv", index=False)
    plot_risk(coverage, figures)
    plot_response(ranking, figures)
