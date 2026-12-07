"""Q3.5 expanded economic-channel screening with a frozen company holdout."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from digitization_ecoml.modeling import company_folds, modeling_config
from .common import KEY, SEED, align, complete, fit_linear, sample_info
from .forest import rscript
from .q3 import LAG_NUM, TWFE, adjust_fdr, clean_outcomes, save_plot
from .q35 import _within_sample


SPLIT_SEED = 137
HOLDOUT_SHARE = .35
TREES = 80
BLOCKS = {
    "rd": ("研发", ("rd_amount", "rd_growth", "z_rd_investment_intensity")),
    "capital": ("资本投资", ("capex_amount", "capex_growth", "z_capex_ratio")),
    "fixed": ("固定资产配置", ("fixed_growth", "capital_share_change")),
    "sales": ("业务规模", ("revenue_log_growth", "revenue_amount", "asset_growth")),
    "profit": ("盈利", ("z_roa", "profit_change")),
    "cash": ("经营现金流", ("cash_amount", "cash_ratio_change")),
    "labor": ("劳动现金支出", ("labor_amount", "labor_growth", "z_labor_cost_ratio")),
    "efficiency": ("资产周转", ("turnover_change",)),
}
CHANNELS = {
    "rd_amount": ("研发投入合计金额", "ln(1+元)×100"),
    "rd_growth": ("研发投入年度增长", "Δln(1+元)×100"),
    "z_rd_investment_intensity": ("研发投入占营业收入", "百分点"),
    "capex_amount": ("资本支出金额", "ln(1+元)×100"),
    "capex_growth": ("资本支出年度增长", "Δln(1+元)×100"),
    "z_capex_ratio": ("资本支出占总资产", "百分点"),
    "fixed_growth": ("固定资产年度增长", "Δln(1+元)×100"),
    "capital_share_change": ("固定资产占比年变化", "百分点"),
    "revenue_log_growth": ("营业收入年度增长", "Δln(元)×100"),
    "revenue_amount": ("营业收入金额", "ln(元)×100"),
    "asset_growth": ("总资产年度增长", "Δln(元)×100"),
    "z_roa": ("总资产净利率", "百分点"),
    "profit_change": ("净利润年变化（有符号变换）", "Δasinh(百万元)×100"),
    "cash_amount": ("经营活动现金流（有符号变换）", "asinh(百万元)×100"),
    "cash_ratio_change": ("经营现金流资产比年变化", "百分点"),
    "labor_amount": ("职工现金支出金额", "ln(1+元)×100"),
    "labor_growth": ("职工现金支出年度增长", "Δln(1+元)×100"),
    "z_labor_cost_ratio": ("职工现金支出占营业收入", "百分点"),
    "turnover_change": ("营业收入/年末总资产的年变化", "比率变化×100"),
}
DOMAINS = {
    "employment": ("E", "net_growth"),
    "education": ("bachelor_share", "bachelor_count"),
    "technical": ("technical_share", "technical_count"),
    "production": ("production_share", "production_count"),
}
LABELS = {
    "E": "就业规模", "net_growth": "年度净就业增长",
    "bachelor_share": "本科及以上占比", "bachelor_count": "本科及以上人数",
    "technical_share": "技术岗位占比", "technical_count": "技术岗位人数",
    "production_share": "生产岗位占比", "production_count": "生产岗位人数",
}
OUTCOME_DOMAIN = {outcome: domain for domain, outcomes in DOMAINS.items() for outcome in outcomes}
LEVELS = [y for outcomes in DOMAINS.values() for y in outcomes if y != "net_growth"]
BASE = [*LAG_NUM, "pre_D"]


def _financial_channels(history):
    fields = [
        "z_rd_investment", "z_rd_investment_intensity", "z_capex", "z_capex_ratio", "z_fixed_assets",
        "z_capital_intensity", "z_operating_revenue", "z_total_assets", "z_roa", "z_net_profit",
        "z_operating_cashflow", "z_cashflow_ratio", "z_employee_cash_paid", "z_labor_cost_ratio",
    ]
    frame = history[KEY + fields].copy()
    frame[fields] = frame[fields].where(history.q_financial.ne("conflict"))
    assets = frame.z_total_assets.where(frame.z_total_assets.gt(0))
    revenue = frame.z_operating_revenue.where(frame.z_operating_revenue.gt(0))
    frame = frame.assign(
        rd_amount=np.log1p(frame.z_rd_investment.where(frame.z_rd_investment.ge(0))),
        capex_amount=np.log1p(frame.z_capex.where(frame.z_capex.ge(0))),
        fixed_amount=np.log1p(frame.z_fixed_assets.where(frame.z_fixed_assets.ge(0))),
        revenue_amount=np.log(revenue), asset_amount=np.log(assets),
        profit_amount=np.arcsinh(frame.z_net_profit / 1e6),
        cash_amount=np.arcsinh(frame.z_operating_cashflow / 1e6),
        labor_amount=np.log1p(frame.z_employee_cash_paid.where(frame.z_employee_cash_paid.ge(0))),
        turnover=revenue / assets,
    )
    differences = {
        "rd_growth": "rd_amount", "capex_growth": "capex_amount", "fixed_growth": "fixed_amount",
        "capital_share_change": "z_capital_intensity", "revenue_log_growth": "revenue_amount",
        "asset_growth": "asset_amount", "profit_change": "profit_amount",
        "cash_ratio_change": "z_cashflow_ratio", "labor_growth": "labor_amount",
        "turnover_change": "turnover",
    }
    frame = align(frame, differences.values(), 1, "last_")
    for target, field in differences.items():
        frame[target] = frame[field] - frame["last_" + field]
    return frame[KEY + list(CHANNELS)]


def prepare_paths(panel, history):
    """Prepare shared fiscal-year variables and one stable training/validation split."""
    panel = clean_outcomes(panel)
    education = panel.q_education.ne("conflict")
    roles = panel.q_occupation.ne("conflict")
    panel = panel.assign(
        bachelor_share=panel.y_bachelor_plus_share,
        technical_share=panel.y_technical_share, production_share=panel.y_production_share,
        bachelor_count=np.log1p((panel.y_bachelor + panel.y_postgraduate).where(education).astype(float)),
        technical_count=np.log1p(panel.y_technical.where(roles).astype(float)),
        production_count=np.log1p(panel.y_production.where(roles).astype(float)),
    )
    panel = panel[KEY + ["D", "x_digital_no_asset", *LAG_NUM, *LEVELS]]
    _, holdout = next(GroupShuffleSplit(n_splits=1, test_size=HOLDOUT_SHARE, random_state=SPLIT_SEED)
                      .split(panel, groups=panel.stock_code))
    panel["held_out"] = False
    panel.iloc[holdout, panel.columns.get_loc("held_out")] = True
    for offset, prefix in [(1, "pre_"), (-1, "mid_"), (-2, "end_")]:
        panel = align(panel, ["D", *LEVELS] if offset == 1 else LEVELS, offset, prefix)
    panel["delta_D"] = panel.D - panel.pre_D
    panel["out_E"] = panel.end_E
    panel["pre_net_growth"] = panel.pre_E
    panel["out_net_growth"] = panel.end_E - panel.mid_E
    for outcome in LEVELS[1:]:
        panel[f"out_{outcome}"] = panel[f"end_{outcome}"] - panel[f"pre_{outcome}"]
    channels = _financial_channels(history)
    for offset, prefix in [(1, "pre_"), (0, "now_"), (-1, "mid_")]:
        right = channels.rename(columns={field: prefix + field for field in CHANNELS})
        panel = panel.merge(right.assign(year=right.year + offset), on=KEY,
                            how="left", validate="one_to_one")
    return panel


def _controls(channels, outcomes):
    return list(dict.fromkeys([*BASE, "pre_E", *[f"pre_{y}" for y in outcomes if y != "net_growth"],
                               *[f"pre_{channel}" for channel in channels]]))


def _jobs():
    for group, (_, channels) in BLOCKS.items():
        first = ["year", *_controls(channels, ("E",))]
        for domain, outcomes in DOMAINS.items():
            second = ["year", "D", *_controls(channels, outcomes)]
            yield {
                "group": group, "domain": domain, "first_inputs": "|".join(first),
                "second_inputs": "|".join(second), "mediators": "|".join("mid_" + m for m in channels),
                "outcomes": "|".join("out_" + y for y in outcomes),
            }


def _fit_screen(jobs, folder, stage):
    jobs.to_csv(folder / "jobs.csv", index=False)
    script = Path(__file__).with_suffix(".R").read_text(encoding="utf-8")
    subprocess.run(
        [rscript(), "--vanilla", "-", "input.csv", "jobs.csv", "summary.csv", "folds.csv",
         stage, str(TREES), str(SEED)],
        input=script, cwd=folder, text=True, check=True,
    )
    return (pd.read_csv(folder / "summary.csv").assign(outcome=lambda x: x.outcome.str.removeprefix("out_")),
            pd.read_csv(folder / "folds.csv").assign(outcome=lambda x: x.outcome.str.removeprefix("out_")))


def annotate_screen(result):
    for prefix in ("first", "second"):
        family = result[["stage", f"{prefix}_p"]].rename(columns={f"{prefix}_p": "p_value"})
        result[f"{prefix}_q"] = adjust_fdr(family, ["stage"]).q_value
    result["passes_both"] = (result.first_ci_low.gt(0) & result.second_ci_low.gt(0)
                             & result.first_q.lt(.05) & result.second_q.lt(.05)
                             & (result.first_positive_folds.ge(3) | result.stage.eq("holdout"))
                             & (result.second_positive_folds.ge(3) | result.stage.eq("holdout")))
    result["group_label"] = result.group.map({key: value[0] for key, value in BLOCKS.items()})
    result["outcome_label"] = result.outcome.map(LABELS)
    return result


def screen(frame, tables):
    discovery_firms = frame.loc[~frame.held_out, KEY].reset_index(drop=True)
    fold_by_firm = {}
    for fold, (_, test) in enumerate(company_folds(discovery_firms, modeling_config()), 1):
        fold_by_firm.update(dict.fromkeys(discovery_firms.loc[test, "stock_code"], fold))
    channels = ["pre_" + field for field in CHANNELS] + ["mid_" + field for field in CHANNELS]
    columns = list(dict.fromkeys([*KEY, "D", *BASE, *channels, *["pre_" + y for y in LEVELS],
                                 *["out_" + y for y in LABELS]]))
    data = frame[columns].assign(fold=frame.stock_code.map(fold_by_firm).fillna(0).astype(int))
    data = data.replace({np.inf: np.nan, -np.inf: np.nan})
    jobs = pd.DataFrame(_jobs())
    with TemporaryDirectory(prefix="digitization-round4-screen-") as tmp:
        folder = Path(tmp)
        data.to_csv(folder / "input.csv", index=False)
        discovery, discovery_folds = _fit_screen(jobs, folder, "discovery")
        discovery["rank_score"] = discovery[["first_gain_pct", "second_gain_pct"]].min(axis=1)
        discovery = discovery.sort_values(["outcome", "rank_score", "group"], ascending=[True, False, True])
        discovery["rank"] = discovery.groupby("outcome").cumcount() + 1
        discovery["selected"] = discovery["rank"].eq(1)
        selected = discovery.loc[discovery.selected, ["group", "domain", "outcome", "rank", "selected"]]
        annotate_screen(discovery).to_csv(tables / "q3_5_round4_screen.csv", index=False)
        chosen_jobs = jobs.merge(selected[["group", "domain"]].drop_duplicates(), on=["group", "domain"])
        holdout, holdout_folds = _fit_screen(chosen_jobs, folder, "holdout")
        holdout = holdout.merge(selected, on=["group", "domain", "outcome"], validate="one_to_one")
        holdout_folds = holdout_folds.merge(selected[["group", "outcome"]], on=["group", "outcome"])
    result = annotate_screen(pd.concat([discovery, holdout], ignore_index=True))
    result.to_csv(tables / "q3_5_round4_screen.csv", index=False)
    fold_results = pd.concat([discovery_folds, holdout_folds], ignore_index=True)
    fold_results.to_csv(tables / "q3_5_round4_screen_folds.csv", index=False)
    return result


def _long_sample(frame, channels, outcomes):
    controls = _controls(channels, outcomes)
    data = complete(frame, ["D", *controls, *["mid_" + m for m in channels],
                             *["out_" + y for y in outcomes]])
    return _within_sample(data), controls


def _fit_paths(data, channels, outcomes, controls, stage, group, window, treatment, mediator_prefix):
    first = {m: fit_linear(data, mediator_prefix + m, treatment, controls, TWFE)[0] for m in channels}
    for outcome in outcomes:
        total, = fit_linear(data, "out_" + outcome, treatment, controls, TWFE)
        for mediator, a in first.items():
            _, b = fit_linear(data, "out_" + outcome, [treatment, mediator_prefix + mediator], controls, TWFE)
            scale = b["iqr"]
            row = {
                "stage": stage, "window": window, "treatment": treatment, "group": group,
                "group_label": BLOCKS[group][0], "domain": OUTCOME_DOMAIN[outcome],
                "outcome": outcome, "outcome_label": LABELS[outcome],
                "outcome_unit": "百分点" if outcome.endswith("_share") else "对数×100",
                "channel": mediator, "channel_label": CHANNELS[mediator][0],
                "channel_unit": CHANNELS[mediator][1], "channel_iqr": 100 * scale,
                "channel_sd": 100 * data[mediator_prefix + mediator].std(),
                **{field: a[field] for field in ("n_obs", "n_firms", "year_min", "year_max", "sample_hash")},
            }
            for name, estimate, step in [("first", a, 1000), ("second", b, 100 * scale), ("total", total, 1000)]:
                row.update({
                    f"{name}_{field}": step * estimate.get(field, np.nan)
                    for field in ("estimate", "ci_low", "ci_high")
                })
                row[f"{name}_p"] = estimate.get("p_value", np.nan)
                row[f"{name}_status"] = estimate["status"]
            if mediator in {"rd_amount", "capex_amount", "labor_amount", "revenue_amount"} and window == "long":
                for field in ("estimate", "ci_low", "ci_high"):
                    row[f"second_amount_up_10pct_{field}"] = 100 * np.log(1.1) * b.get(field, np.nan)
            yield row


def _fdr_paths(paths):
    for name in ("first", "second", "total"):
        # The first and total regressions are identical for both members of a
        # domain wherever sample and dependent variable coincide.
        key = ["stage", "window", "group", "domain", "sample_hash"]
        if name != "total":
            key.append("channel")
        if name != "first":
            key.append("outcome")
        distinct = paths.drop_duplicates(key).copy()
        distinct["p_value"] = distinct[f"{name}_p"]
        distinct[f"{name}_q"] = adjust_fdr(distinct, ["stage", "window"]).q_value
        paths = paths.merge(distinct[[*key, f"{name}_q"]], on=key, validate="many_to_one")
    return paths


def training_paths(frame, tables):
    training = frame.loc[~frame.held_out]
    rows = []
    for group, (_, channels) in BLOCKS.items():
        print(f"Q3.5 training path estimates: {group}", flush=True)
        for outcomes in DOMAINS.values():
            data, controls = _long_sample(training, channels, outcomes)
            rows.extend(_fit_paths(data, channels, outcomes, controls, "discovery", group, "long", "D", "mid_"))
    summary = _fdr_paths(pd.DataFrame(rows))
    summary.to_csv(tables / "q3_5_round4_paths.csv", index=False)
    return summary


def _timing(frame, active):
    heldout = frame.loc[frame.held_out]
    paths = []
    for group, outcomes in active.items():
        channels = BLOCKS[group][1]
        for cohort in DOMAINS.values():
            targets = [y for y in cohort if y in outcomes]
            if not targets:
                continue
            matched, controls = _long_sample(heldout, channels, cohort)
            paths.extend(_fit_paths(matched, channels, cohort, controls, "holdout", group, "long", "D", "mid_"))
            if group == "capital":
                overlap = complete(matched, ["x_digital_no_asset"])
                paths.extend(_fit_paths(overlap, channels, targets, controls, "holdout", group,
                                        "long_no_digital_assets", "x_digital_no_asset", "mid_"))
            if group == "labor" and "E" in targets:
                staffed = _within_sample(complete(matched, ["mid_E"]))
                paths.extend(_fit_paths(staffed, ["labor_amount"], ["E"], [*controls, "mid_E"],
                                        "holdout", group, "staffing_diagnostic", "D", "mid_"))
            for window, from_mid, from_y in [("same_year_change", "now_", ""), ("ordered_change", "mid_", "end_")]:
                m = {f"response_{x}": heldout[from_mid + x] - heldout["pre_" + x] for x in channels}
                y = {
                    f"out_{k}": heldout[from_y + base] - heldout[f"pre_{base}"]
                    for k in targets for base in [k if k != "net_growth" else "E"]
                }
                data = complete(heldout.assign(**m, **y), ["delta_D", *controls, *m, *y])
                data = _within_sample(data)
                paths.extend(_fit_paths(data, channels, targets, controls, "holdout", group, window,
                                        "delta_D", "response_"))
    return _fdr_paths(pd.DataFrame(paths))


def _coverage(frame, tables):
    rows = []
    for stage, part in frame.groupby("held_out"):
        cohort = "holdout" if stage else "discovery"
        for group, (group_label, channels) in BLOCKS.items():
            for channel in channels:
                observed = part[f"mid_{channel}"].notna()
                prior = part[f"pre_{channel}"].notna()
                rows.append({
                    "stage": cohort, "group": group, "group_label": group_label, "channel": channel,
                    "channel_label": CHANNELS[channel][0], "channel_unit": CHANNELS[channel][1],
                    "n_anchor_obs": len(part), "n_mid_observed": int(observed.sum()),
                    "coverage_mid": observed.mean(), "n_pre_mid_observed": int((observed & prior).sum()),
                    **sample_info(part.loc[observed & prior]),
                })
    pd.DataFrame(rows).to_csv(tables / "q3_5_round4_candidates.csv", index=False)


def _plot_screen(summary, figures):
    train = summary.loc[summary.stage.eq("discovery")]
    test = summary.loc[summary.stage.eq("holdout")].set_index("outcome").reindex(LABELS)
    score = train.pivot(index="group", columns="outcome", values="rank_score").reindex(index=BLOCKS, columns=LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]})
    left, right = axes
    values = score.to_numpy()
    limit = np.abs(values).max()
    heat = left.imshow(values, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    left.set_xticks(range(len(LABELS)), LABELS.values(), rotation=35, ha="right")
    left.set_yticks(range(len(BLOCKS)), [name for name, _ in BLOCKS.values()])
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            color = "white" if abs(values[i, j]) > .55 * limit else "#263238"
            left.text(j, i, f"{values[i, j]:+.2f}", ha="center", va="center", fontsize=8, color=color)
    left.set_title("训练企业内五折 · 两段误差改善的较小值")
    fig.colorbar(heat, ax=left, label="误差改善（%）", shrink=.65)
    position = np.arange(len(test))
    for prefix, color, offset, label in [("first", "#037783", -.14, "数字化预测渠道"),
                                          ("second", "#B2552F", .14, "渠道预测就业")]:
        gain = test[f"{prefix}_gain_pct"]
        right.errorbar(gain, position + offset,
                       xerr=[gain - test[f"{prefix}_ci_low"], test[f"{prefix}_ci_high"] - gain],
                       fmt="o", capsize=3, color=color, label=label)
    right.axvline(0, color="0.5", linewidth=1)
    right.set_yticks(position, [f"{LABELS[y]} · {test.loc[y, 'group_label']}" for y in test.index])
    right.invert_yaxis()
    right.set_xlabel("留出企业的误差改善（%）与企业聚类 95% 区间")
    right.set_title("每项就业结局的首选渠道 · 独立企业复核")
    right.legend(loc="best", frameon=False)
    save_plot(fig, figures / "q3_5_round4_screen")


def _plot_matched_paths(validation, figures):
    rows = validation.loc[validation.window.eq("long")].set_index(["channel", "outcome"])
    preferred = [("rd_amount", "bachelor_count"), ("rd_amount", "technical_count"),
                 ("revenue_amount", "technical_count"), ("capex_amount", "E")]
    paths = rows.reindex(preferred).dropna(subset=["n_firms"]).head(3)
    fig, axes = plt.subplots(len(paths), 1, figsize=(10, 1.6 * len(paths) + .5),
                             squeeze=False, layout="constrained")
    for ax, ((_, outcome), row) in zip(axes[:, 0], paths.iterrows()):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        for x, label in [(0.1, "综合数字化指数\n第 t 年 +10 点"),
                         (0.5, row.channel_label + "\n第 t+1 年"),
                         (0.9, row.outcome_label + ("\n第 t+2 年" if outcome == "E"
                                                    else "变化\n第 t−1 年至第 t+2 年"))]:
            ax.text(x, .48, label, ha="center", va="center", fontsize=9,
                    bbox={"boxstyle": "round,pad=.35", "facecolor": "#EAF3F1", "edgecolor": "#007F86"})
        for x, label, prefix in [(.295, "渠道对数×100", "first"),
                                 (.70, "就业对数×100", "second_amount_up_10pct")]:
            ax.annotate("", xy=(x + .105, .48), xytext=(x - .09, .48),
                        arrowprops={"arrowstyle": "->", "color": "#007F86"})
            ax.text(x, .72, f"{row[prefix + '_estimate']:+.2f} "
                    f"[{row[prefix + '_ci_low']:+.2f}, {row[prefix + '_ci_high']:+.2f}]\n{label}",
                    ha="center", fontsize=8)
        ax.text(.5, .10, f"{int(row.n_firms):,} 家、{int(row.n_obs):,} 条 · "
                f"总体关系 {row.total_estimate:+.2f} [{row.total_ci_low:+.2f}, {row.total_ci_high:+.2f}]",
                ha="center", fontsize=8)
    fig.suptitle("经营渠道与就业人数的留出样本路径")
    fig.supxlabel("第二段对应渠道金额高 10%（研发按 1+金额计算） · 企业和年份固定效应 · 95% 区间",
                  fontsize=9)
    save_plot(fig, figures / "q3_5_round4_count_paths")


def finish_paths(frame, discovered, summary, tables, figures):
    eligible = discovered.loc[discovered.group.ne("labor") & discovered.first_q.lt(.05)
                              & discovered.second_q.lt(.05)].copy()
    candidates = (eligible.assign(stage_p=eligible[["first_p", "second_p"]].max(axis=1))
                         .sort_values(["stage_p", "channel"]).drop_duplicates("outcome"))
    alternatives = set(zip(candidates.group, candidates.outcome))
    predicted = set(zip(*summary.loc[summary.stage.eq("holdout"), ["group", "outcome"]].to_numpy().T))
    benchmarks = {("capital", "E"), ("labor", "E")}
    priorities = predicted | alternatives | benchmarks
    active = {}
    for group, outcome in sorted(priorities):
        active.setdefault(group, set()).add(outcome)
    validation = _timing(frame, active)
    pairs = list(zip(validation.group, validation.outcome))
    validation["screen_priority"] = [pair in predicted for pair in pairs]
    validation["training_path_priority"] = [pair in alternatives for pair in pairs]
    validation["prior_benchmark"] = [pair in benchmarks for pair in pairs]
    validation["paired_context"] = [pair not in priorities for pair in pairs]
    full = pd.concat([discovered, validation], ignore_index=True)
    full.to_csv(tables / "q3_5_round4_paths.csv", index=False)
    _coverage(frame, tables)
    _plot_screen(summary, figures)
    _plot_matched_paths(validation, figures)


def run(panel, history, tables, figures):
    frame = prepare_paths(panel, history)
    discovered = training_paths(frame, tables)
    summary = screen(frame, tables)
    finish_paths(frame, discovered, summary, tables, figures)
