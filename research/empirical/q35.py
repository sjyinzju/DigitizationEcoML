"""Q3.5. Firm-fold channel screening and matched fiscal-year path estimates."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from digitization_ecoml.modeling import company_folds, modeling_config
from .common import KEY, SEED, _interval, absorb, align, complete, fit_linear, sample_info
from .forest import rscript
from .q3 import GROWTH, LAG_NUM, SHARES, TWFE, adjust_fdr, clean_outcomes, save_plot


GROUPS = {
    "capital": ("资本投资", ["capex_amount", "capex_growth", "z_capex_ratio"], [SHARES[1], SHARES[2]]),
    "rd": ("研发投入", ["rd_amount", "z_rd_investment_intensity"], SHARES[:2]),
    "sales": ("业务扩张", ["revenue_log_growth"], [GROWTH, "y_sales_share"]),
    "labor": ("劳动现金支出", ["labor_amount", "z_labor_cost_ratio"], [SHARES[1]]),
}
CHANNELS = {
    "capex_amount": ("资本支出金额", "ln(1+元)×100", ["_cashflow_public"]),
    "capex_growth": ("资本支出年度对数增长", "ln(1+元) 差×100", ["_cashflow_public"]),
    "z_capex_ratio": ("资本支出 / 资产", "百分点", ["_cashflow_public", "_balancesheet_public"]),
    "rd_amount": ("研发投入合计金额", "ln(1+元)×100", ["_rd_public"]),
    "z_rd_investment_intensity": ("研发投入合计 / 营收", "百分点", ["_rd_public", "_income_public"]),
    "revenue_log_growth": ("营业收入年度对数增长", "ln(元) 差×100", ["_income_public"]),
    "labor_amount": ("职工现金支出金额", "ln(1+元)×100", ["_cashflow_public"]),
    "z_labor_cost_ratio": ("职工现金支出 / 营收", "百分点", ["_cashflow_public", "_income_public"]),
    "z_rd_intensity": ("利润表研发费用 / 营收", "百分点", ["_rd_expense_public", "_income_public"]),
    "z_growth": ("营业收入年度同比", "百分点", ["_income_public"]),
    "asset_amount": ("资产金额", "ln(元)×100", ["_balancesheet_public"]),
    "revenue_amount": ("营业收入金额", "ln(元)×100", ["_income_public"]),
}
OUTCOMES = ["E", *SHARES, GROWTH, "y_sales_share"]
BASE_CONTROLS = [*LAG_NUM, "pre_D"]


def _frame(panel, history):
    panel = clean_outcomes(panel)
    source = history.copy()
    fields = ["z_capex", "z_rd_investment", "z_employee_cash_paid", "z_operating_revenue", "z_total_assets",
              *[x for x in CHANNELS if x.startswith("z_")]]
    source.loc[source.q_financial.eq("conflict"), fields] = np.nan
    for target, field in [("capex_amount", "z_capex"), ("rd_amount", "z_rd_investment"),
                          ("labor_amount", "z_employee_cash_paid")]:
        source[target] = np.log1p(source[field].where(source[field].ge(0)))
    source["asset_amount"] = np.log(source.z_total_assets.where(source.z_total_assets.gt(0)))
    source["revenue_amount"] = np.log(source.z_operating_revenue.where(source.z_operating_revenue.gt(0)))
    source = align(source, ["capex_amount", "revenue_amount", "_cashflow_public", "_income_public"], 1, "prev_")
    source["capex_growth"] = source.capex_amount - source.prev_capex_amount
    source["revenue_log_growth"] = source.revenue_amount - source.prev_revenue_amount
    for channel, (_, _, dates) in CHANNELS.items():
        if channel == "capex_growth":
            dates = [*dates, "prev__cashflow_public"]
        if channel in {"revenue_log_growth", "z_growth"}:
            dates = [*dates, "prev__income_public"]
        source[f"date_{channel}"] = source[dates].max(axis=1).where(source[dates].notna().all(axis=1))

    frame = align(panel, [*OUTCOMES, "D"], 1, "pre_")
    frame = align(frame, ["E"], -1, "mid_")
    frame = align(frame, [*OUTCOMES, "_annual_public"], -2, "out_")
    frame = align(frame, ["E", "D"], 2, "earlier_")
    source_fields = list(CHANNELS)
    middle = panel[KEY].merge(source[KEY + source_fields + [f"date_{x}" for x in CHANNELS]],
                              on=KEY, how="left", validate="one_to_one")
    for data, fields, offset, prefix in [
        (source, source_fields, 1, "pre_"),
        (source, ["capex_amount"], 2, "earlier_"),
        (middle, source_fields + [f"date_{x}" for x in CHANNELS], -1, "mid_"),
    ]:
        shifted = data[KEY + fields].rename(columns={x: prefix + x for x in fields})
        frame = frame.merge(shifted.assign(year=shifted.year + offset), on=KEY, how="left", validate="one_to_one")
    return frame


def _within_sample(frame):
    # Same repeated-firm/year sample for the three equations and all diagnostics.
    while len(frame):
        repeat = frame.stock_code.duplicated(keep=False) & frame.year.duplicated(keep=False)
        if repeat.all():
            break
        frame = frame.loc[repeat]
    return frame.reset_index(drop=True)


def _controls(channels, outcome):
    return [*BASE_CONTROLS, f"pre_{outcome}", *[f"pre_{x}" for x in channels]]


def _sample(frame, channels, outcome):
    base = complete(frame, ["D", "out_" + outcome, *BASE_CONTROLS, f"pre_{outcome}"])
    observed_middle = complete(base, [f"mid_{x}" for x in channels])
    with_baseline = complete(observed_middle, _controls(channels, outcome))
    return _within_sample(with_baseline), {
        "n_baseline_outcome": len(base),
        "n_middle_observed": len(observed_middle),
        "n_pre_channel_observed": len(with_baseline),
    }


def _strict(data, channels):
    dates = data[[f"mid_date_{x}" for x in channels]]
    return (dates.notna().all(axis=1) & data._annual_public.lt(dates.min(axis=1))
            & dates.max(axis=1).lt(data.out__annual_public))


def _paths(data, group, channels, outcome, spec, treatment="D", controls=None):
    controls = _controls(channels, outcome) if controls is None else controls
    target = "out_" + outcome
    total, = fit_linear(data, target, treatment, controls, TWFE)
    for channel in channels:
        mediator = "mid_" + channel
        first, = fit_linear(data, mediator, treatment, controls, TWFE)
        _, second = fit_linear(data, target, [treatment, mediator], controls, TWFE)
        channel_step = second["iqr"]
        label, channel_unit, _ = CHANNELS[channel]
        row = dict(spec=spec, group=group, group_label=GROUPS[group][0], outcome=outcome,
                   channel=channel, channel_label=label, treatment=treatment, timeline="D(t) → M(t+1) → Y(t+2)",
                   treatment_step_points=10, channel_unit=channel_unit, treatment_year_min=first["year_min"],
                   treatment_year_max=first["year_max"], channel_year_min=first["year_min"] + 1,
                   channel_year_max=first["year_max"] + 1, outcome_year_min=first["year_min"] + 2,
                   outcome_year_max=first["year_max"] + 2, channel_iqr=100 * channel_step,
                   channel_median=100 * data[mediator].median(),
                   outcome_unit="百分点" if outcome in [*SHARES, "y_sales_share"] else "对数点×100",
                   n_obs=first["n_obs"], n_firms=first["n_firms"], sample_hash=first["sample_hash"])
        for name, result, multiplier in [("first", first, 1000), ("second", second, 100 * channel_step),
                                         ("total", total, 1000)]:
            for field in ["estimate", "ci_low", "ci_high"]:
                row[f"{name}_{field}"] = multiplier * result[field]
            row[f"{name}_p"] = result["p_value"]
        if channel in ["capex_amount", "rd_amount", "labor_amount"]:
            for field in ["estimate", "ci_low", "ci_high"]:
                row[f"second_positive_10pct_amount_{field}"] = 100 * np.log(1.1) * second[field]
        yield row


def _screen(frame, tables):
    groups = {key: value[1] for key, value in GROUPS.items()}
    channels = [x for indicators in groups.values() for x in indicators]
    # The existing raw revenue-growth specification is an explicit sensitivity;
    # log growth is the trained target so extreme ratios do not dominate MSE.
    data, attrition = _sample(frame, channels, "E")
    baseline = data[_controls(channels, "E")].rename(columns=lambda x: f"pre_{x}")
    baseline["pre_year"] = data.year
    baseline["pre_financial"] = data.is_financial.astype(int)
    payload = pd.concat([data[["stock_code", "D", "out_E", *[f"mid_{x}" for x in channels]]], baseline], axis=1)
    folds = list(company_folds(data[KEY], modeling_config()))
    for fold, (_, test) in enumerate(folds, 1):
        payload.loc[test, "fold"] = fold
    jobs = []
    for channel in channels:
        jobs.extend([(f"{channel}_base", f"mid_{channel}", ""), (f"{channel}_D", f"mid_{channel}", "D")])
    jobs.append(("E_base", "out_E", "D"))
    for group, indicators in groups.items():
        jobs.append((f"E_{group}", "out_E", "|".join(["D", *[f"mid_{x}" for x in indicators]])))

    with TemporaryDirectory(prefix="digitization-channels-") as tmp:
        folder = Path(tmp)
        payload.to_csv(folder / "input.csv", index=False)
        pd.DataFrame(jobs, columns=["model", "target", "additional"]).to_csv(folder / "jobs.csv", index=False)
        script = Path(__file__).with_suffix(".R").read_text(encoding="utf-8")
        subprocess.run([rscript(), "--vanilla", "-", "input.csv", "jobs.csv", "predictions.csv"],
                       input=script, cwd=folder, text=True, check=True)
        prediction = pd.read_csv(folder / "predictions.csv")

    rows, details = [], []
    for group, indicators in groups.items():
        tests = [
            ("D_to_M", [f"mid_{x}" for x in indicators], [f"{x}_base" for x in indicators],
             [f"{x}_D" for x in indicators]),
            ("M_to_Y_given_D", ["out_E"], ["E_base"], [f"E_{group}"]),
        ]
        row = dict(group=group, group_label=GROUPS[group][0], indicators="|".join(indicators),
                   validation="five company folds, internal", **sample_info(data), **attrition)
        for stage, targets, base_names, full_names in tests:
            actual = data[targets].to_numpy()
            base_loss = (actual - prediction[base_names].to_numpy()) ** 2
            full_loss = (actual - prediction[full_names].to_numpy()) ** 2
            diff = base_loss - full_loss
            means = base_loss.mean(axis=0)
            gain = diff.mean(axis=0) / means
            # Delta method for ratios of paired sample loss means.
            influence = ((diff - gain * base_loss) / means).mean(axis=1)
            scores = pd.Series(influence).groupby(data.stock_code).sum()
            n_firms = len(scores)
            se = np.linalg.norm(scores) * np.sqrt(n_firms / (n_firms - 1)) / len(data)
            lo, hi, p = _interval(float(gain.mean()), se, n_firms)
            positives = 0
            for fold, (train, test) in enumerate(folds, 1):
                fold_gain = (diff[test].mean(axis=0) / base_loss[test].mean(axis=0)).mean()
                positives += int(fold_gain > 0)
                details.append(dict(group=group, stage=stage, fold=fold, gain_pct=100 * fold_gain,
                                    train_firms=data.iloc[train].stock_code.nunique(), **sample_info(data.iloc[test])))
            row.update({f"{stage}_gain_pct": 100 * gain.mean(), f"{stage}_ci_low": 100 * lo,
                        f"{stage}_ci_high": 100 * hi, f"{stage}_p_value": p, f"{stage}_folds_positive": positives})
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["rank_score"] = summary[["D_to_M_gain_pct", "M_to_Y_given_D_gain_pct"]].min(axis=1)
    summary = summary.sort_values("rank_score", ascending=False)
    summary["rank"] = np.arange(1, len(summary) + 1)
    first_ok = summary.D_to_M_ci_low.gt(0) & summary.D_to_M_folds_positive.ge(4)
    second_ok = summary.M_to_Y_given_D_ci_low.gt(0) & summary.M_to_Y_given_D_folds_positive.ge(4)
    summary["screening_reason"] = np.select(
        [first_ok & second_ok, first_ok, second_ok],
        ["both_stages_improve", "channel_lacks_employment_prediction", "D_lacks_channel_prediction"],
        default="neither_stage_meets_rule",
    )
    summary.to_csv(tables / "q3_5_ml_screen.csv", index=False)
    pd.DataFrame(details).to_csv(tables / "q3_5_ml_folds.csv", index=False)
    return summary


def _support(data):
    data = data.assign(prior_D_tertile=pd.qcut(data.pre_D, 3, labels=[1, 2, 3]))
    support, eligible = [], []
    for (year, tertile), subgroup in data.groupby(["year", "prior_D_tertile"], observed=True):
        low, high = [subgroup.loc[subgroup.D.between(d - 2.5, d + 2.5)] for d in [40, 50]]
        f0, f1 = low.stock_code.nunique(), high.stock_code.nunique()
        low05, low95 = low.mid_capex_amount.quantile([.05, .95])
        high05, high95 = high.mid_capex_amount.quantile([.05, .95])
        span = max(low95 - low05, high95 - high05)
        fraction = max(0, min(low95, high95) - max(low05, high05)) / span if span > 0 else 0
        passes = f0 >= 30 and f1 >= 30 and fraction >= .5
        local = subgroup.loc[subgroup.D.between(30, 60)]
        support.append(dict(year=year, prior_D_tertile=tertile, prior_D_min=subgroup.pre_D.min(),
                            prior_D_max=subgroup.pre_D.max(), D40_firms=f0, D50_firms=f1,
                            D40_M_p05=low05 if f0 >= 5 else np.nan, D40_M_p95=low95 if f0 >= 5 else np.nan,
                            D50_M_p05=high05 if f1 >= 5 else np.nan, D50_M_p95=high95 if f1 >= 5 else np.nan,
                            M_overlap_min_fraction=fraction if min(f0, f1) >= 5 else np.nan,
                            passes=passes, local_n_obs=len(local),
                            local_n_firms=local.stock_code.nunique()))
        if passes:
            eligible.append(local)
    sample = _within_sample(pd.concat(eligible)) if eligible else data.iloc[:0]
    return sample, pd.DataFrame(support)


def _within_scores(data, outcome, terms, controls):
    """Within-model coefficients and firm-summed influence for joint inference."""
    codes = [pd.factorize(data[x])[0] for x in TWFE]
    values = absorb(data[[outcome, *terms, *controls]].to_numpy(dtype=float), codes)
    x, y = values[:, 1:], values[:, 0]
    norms = np.linalg.norm(x, axis=0)
    valid = norms > 1e-9
    z = x[:, valid] / norms[valid]
    gram = z.T @ z
    inverse = np.linalg.pinv(gram, hermitian=True, rcond=1e-10)
    beta = inverse @ z.T @ y
    errors = y - z @ beta
    g, n = data.stock_code.nunique(), len(data)
    rank = int(np.trace(inverse @ gram).round())
    correction = g / (g - 1) * (n - 1) / max(1, n - rank - data.year.nunique())
    sums = np.zeros((g, z.shape[1]))
    np.add.at(sums, codes[0], z * errors[:, None])
    columns = len(terms)
    return ((beta / norms[valid])[:columns], np.sqrt(correction) *
            ((sums @ inverse) / norms[valid])[:, :columns])


def _g_computation(data, channels):
    meta = dict(**sample_info(data), treatment_from=40, treatment_to=50,
                outcome="E", channel="capex_amount", outcome_unit="对数点×100",
                method="linear interventional g-computation; 3999 joint firm multiplier draws", seed=SEED)
    if data.stock_code.nunique() < 200:
        return [dict(meta, status="under_200_repeat_firms_in_supported_strata")]
    controls = _controls(channels, "E")
    a, ia = _within_scores(data, "mid_capex_amount", ["D"], controls)
    b, ib = _within_scores(data, "out_E", ["D", "mid_capex_amount"], controls)
    rng = np.random.default_rng(SEED)
    influences = np.column_stack([ia, ib])
    variations = np.vstack([rng.choice([-1., 1.], size=(size, len(influences))) @ influences
                            for size in [200] * 19 + [199]])
    a_draw = a[0] + variations[:, 0]
    direct_draw = b[0] + variations[:, 1]
    b_draw = b[1] + variations[:, 2]
    rows = []
    for quantity, estimate, draws in [
        ("indirect", a[0] * b[1], a_draw * b_draw),
        ("direct", b[0], direct_draw),
        ("total", b[0] + a[0] * b[1], direct_draw + a_draw * b_draw),
    ]:
        lower, upper = np.quantile(draws * 1000, [.025, .975])
        rows.append(dict(meta, status="estimated_under_assumptions", quantity=quantity,
                         estimate=estimate * 1000, ci_low=lower, ci_high=upper))
    return rows


def _placebo(data, series):
    if series == "E":
        data = data.assign(placebo=data.pre_E - data.earlier_E)
    else:
        data = data.assign(placebo=data.pre_capex_growth)
    controls = [x.replace("lag1_", "lag2_") for x in LAG_NUM] + ["earlier_D", f"earlier_{series}"]
    variables = ["D", "placebo", *controls]
    subset = complete(data, variables)
    estimate, = fit_linear(subset, "placebo", "D", controls, TWFE)
    return dict(outcome=series, placebo_dates="t−2→t−1", **estimate,
                **{f"{x}_display": estimate[x] * 1000 for x in ["estimate", "ci_low", "ci_high"]})


def _plot_path(row, path, *, indirect=None, adjusted=None):
    fig, ax = plt.subplots(figsize=(11, 4.7), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for x, title in [(0.13, "t 年\n数字化综合指数"), (0.5, f"t+1 年\n{row.channel_label}"),
                     (0.87, "t+2 年\n就业人数对数")]:
        ax.text(x, .61, title, ha="center", va="center", fontsize=12, color="#17515C",
                bbox=dict(boxstyle="round,pad=.5", facecolor="#EAF3F1", edgecolor="#008188"))
    for left, right in [(.255, .388), (.61, .755)]:
        ax.annotate("", xy=(right, .61), xytext=(left, .61),
                    arrowprops=dict(arrowstyle="->", color="#008188", lw=1.5))
    second = "second_positive_10pct_amount" if adjusted is not None else "second"
    for x, kind, unit in [(.31, "first", f"{row.channel_label} ln(1+元)×100"), (.69, second, "就业对数×100")]:
        value = f"{row[f'{kind}_estimate']:+.2f} [{row[f'{kind}_ci_low']:+.2f}, {row[f'{kind}_ci_high']:+.2f}]"
        ax.text(x, .79, f"{value}\n{unit}", ha="center", va="center", fontsize=10)
    step = ("1+职工现金支出额提高 10%" if adjusted is not None
            else f"资本支出提高一四分位距（{row.channel_iqr:.1f} 对数点×100）")
    ax.text(.5, .34, f"综合指数 +10 点  ·  第二段：{step}", ha="center", fontsize=10)
    ax.text(.5, .23,
            f"总体关系 {row.total_estimate:+.2f} [{row.total_ci_low:+.2f}, {row.total_ci_high:+.2f}] 就业对数×100",
            ha="center", fontsize=10)
    if indirect and indirect.get("status") == "estimated_under_assumptions":
        ax.text(.5, .13, f"40→50 支撑样本的模型间接量 {indirect['estimate']:+.2f} "
                f"[{indirect['ci_low']:+.2f}, {indirect['ci_high']:+.2f}] 就业对数×100", ha="center", fontsize=9)
    if adjusted is not None:
        ax.text(.5, .13, "调整 t+1 年在岗人数后的第二段 "
                f"{adjusted[f'{second}_estimate']:+.2f} [{adjusted[f'{second}_ci_low']:+.2f}, "
                f"{adjusted[f'{second}_ci_high']:+.2f}] 就业对数×100", ha="center", fontsize=9)
    ax.text(.5, .04, f"主路径 {row.n_firms:,} 家企业、{row.n_obs:,} 条企业年度 · 企业聚类 95% 区间",
            ha="center", fontsize=9)
    ax.set_title(f"数字化、{row.channel_label}与后续就业规模", fontsize=15)
    save_plot(fig, path)


def run(panel, history, tables, figures):
    frame = _frame(panel, history)
    rows, coverage = [], []
    main_capital = None
    for group, (_, channels, outcomes) in GROUPS.items():
        for outcome in ["E", *outcomes]:
            data, attrition = _sample(frame, channels, outcome)
            strict = _strict(data, channels)
            coverage.append(dict(group=group, outcome=outcome, **attrition, **sample_info(data),
                                 n_D_and_final_outcome=int(frame[["D", "out_" + outcome]].notna().all(axis=1).sum()),
                                 strict_n_obs=int(strict.sum()), strict_n_firms=data.loc[strict, "stock_code"].nunique(),
                                 firm_years_financial=int(data.is_financial.sum()),
                                 firm_years_ST=int(data.is_st.sum())))
            rows.extend(_paths(data, group, channels, outcome, "main_common_group"))
            if group == "capital" and outcome == "E":
                main_capital = data
                rows.extend(_paths(data, group, channels, outcome, "without_D_asset", "x_digital_no_asset"))
                rows.extend(_paths(_within_sample(data.loc[strict]), group, channels, outcome, "strict_disclosure"))
                for scale in ["asset_amount", "revenue_amount"]:
                    common = _within_sample(complete(data, [f"mid_{scale}", f"pre_{scale}"]))
                    rows.extend(_paths(common, group, [scale, "capex_amount"], outcome, "capital_scale_" + scale,
                                       controls=[*_controls(channels, outcome), f"pre_{scale}"]
                                       if scale == "revenue_amount" else _controls(channels, outcome)))
            if group == "rd" and outcome in ["E", SHARES[0]]:
                proxies = [*channels, "z_rd_intensity"]
                common, _ = _sample(frame, proxies, outcome)
                rows.extend(_paths(common, group, proxies, outcome, "rd_expense_common"))
            if group == "sales":
                proxies = [*channels, "z_growth"]
                common, _ = _sample(frame, proxies, outcome)
                rows.extend(_paths(common, group, proxies, outcome, "raw_revenue_growth"))
            if group == "labor" and outcome == "E":
                # Post-screen diagnostic: current staffing can drive both the wage
                # bill and next-year employment. Both rows retain identical firms.
                common = _within_sample(complete(data, ["mid_E"]))
                controls = _controls(channels, outcome)
                for spec, covariates in [("labor_t1_employment_common", controls),
                                         ("labor_t1_employment_adjusted", [*controls, "mid_E"])]:
                    rows.extend(_paths(common, group, ["labor_amount"], outcome, spec, controls=covariates))

    channels = GROUPS["capital"][1]
    supported, support = _support(main_capital)
    indirect = _g_computation(supported, channels)
    if indirect[0]["status"] == "estimated_under_assumptions":
        rows.extend(_paths(supported, "capital", channels, "E", "support_40_to_50"))
        rows.extend(_paths(supported, "capital", channels, "E", "support_without_D_asset", "x_digital_no_asset"))
    results = pd.DataFrame(rows)
    for name in ["first", "second", "total"]:
        main = results.spec.eq("main_common_group")
        family = results.loc[main, ["spec", f"{name}_p"]].rename(columns={f"{name}_p": "p_value"})
        results.loc[main, f"{name}_q"] = adjust_fdr(family, ["spec"]).q_value

    print("Q3.5 screening four channel blocks in firm-isolated R folds", flush=True)
    screen = _screen(frame, tables)
    evidence = results.merge(screen[["group", "rank", "screening_reason"]], on="group", validate="many_to_one")
    evidence["robustness"] = evidence.group.map({
        "capital": "同样本比较金额、增速、强度；去掉数字资产、严格公告顺序、规模对照和事前趋势",
        "rd": "同样本比较投入金额、投入强度，加用利润表研发费用率",
        "sales": "同样本比较对数增速和原始同比",
        "labor": "同样本比较现金金额和营收占比；事后诊断调整渠道同年就业",
    })
    evidence["economic_interpretation"] = evidence.channel.map({
        "capex_amount": "购建固定、无形和其他长期资产的现金投入规模",
        "capex_growth": "相邻年度资本支出规模变化，保留零额",
        "z_capex_ratio": "单位总资产对应的资本支出，反映投资强度",
        "rd_amount": "费用化和资本化研发投入合计",
        "z_rd_investment_intensity": "单位营业收入对应的研发投入",
        "revenue_log_growth": "连续财年可比营业收入增速，适用于正收入",
        "labor_amount": "企业向职工及为职工支付的现金规模",
        "z_labor_cost_ratio": "单位营业收入对应的职工现金支出",
        "z_rd_intensity": "利润表研发费用相对于营业收入",
        "z_growth": "可比营业收入原始同比，受极小基数影响",
        "asset_amount": "资产存量规模的同步对照",
        "revenue_amount": "业务收入规模的同步对照",
    })
    capex = evidence.group.eq("capital") & evidence.channel.eq("capex_amount") & evidence.outcome.eq("E")
    mediation = pd.DataFrame(indirect)
    indirect_row = next((x for x in indirect if x.get("quantity") == "indirect"), indirect[0])
    evidence["indirect_status"] = np.where(capex, indirect_row["status"], "not_prespecified_for_g_computation")
    for field in ["estimate", "ci_low", "ci_high"]:
        evidence.loc[capex & evidence.spec.eq("support_40_to_50"), f"indirect_{field}"] = indirect_row.get(field, np.nan)
    evidence.to_csv(tables / "q3_5_channel_evidence.csv", index=False)
    pd.DataFrame(coverage).to_csv(tables / "q3_5_channel_attrition.csv", index=False)
    support.to_csv(tables / "q3_5_mediation_support.csv", index=False)
    mediation.to_csv(tables / "q3_5_mediation.csv", index=False)
    pd.DataFrame([_placebo(main_capital, x) for x in ["E", "capex_amount"]]).to_csv(
        tables / "q3_5_pretrends.csv", index=False)
    overlap = main_capital[["x_asset_score", "x_intangible_assets", "mid_capex_amount", "mid_z_capex_ratio",
                            "mid_capex_growth", "mid_asset_amount"]].corr(method="spearman")
    overlap.loc[["x_asset_score", "x_intangible_assets"], :].to_csv(tables / "q3_5_accounting_overlap.csv")
    _plot_path(evidence.loc[capex & evidence.spec.eq("main_common_group")].iloc[0],
               figures / "q3_5_capital_path", indirect=indirect_row)
    labor_common = evidence.loc[evidence.spec.eq("labor_t1_employment_common")].iloc[0]
    labor_adjusted = evidence.loc[evidence.spec.eq("labor_t1_employment_adjusted")].iloc[0]
    _plot_path(labor_common, figures / "q3_5_labor_path", adjusted=labor_adjusted)
