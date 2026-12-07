import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from .common import CATEGORICAL, CORE, KEY, NUMERIC, absorb, align, complete, difference, fit_dml, fit_linear


SHARES = ["y_bachelor_plus_share", "y_technical_share", "y_production_share"]
GROWTH = "y_employees_log_growth"
OUTCOMES = ["E", *SHARES]
LAG_CORE = [f"lag1_{x}" for x in CORE]
LAG_NUM = [f"lag1_{x}" for x in NUMERIC]
TWFE = ("stock_code", "year")
TECHNOLOGY = ["x_bigdata", "x_ai", "x_mobile", "x_cloud", "x_iot", "x_blockchain"]
DIRECTIONS = ["x_dta", "x_ibm", "x_im", "x_mis"]
LABELS = dict(zip(
    [*OUTCOMES, GROWTH, "y_sales_share", *TECHNOLOGY, *DIRECTIONS],
    ["员工人数对数", "本科及以上占比", "技术人员占比", "生产人员占比", "就业对数增长", "销售人员占比",
     "大数据", "人工智能", "移动互联", "云计算", "物联网", "区块链",
     "数字技术应用", "互联网商业模式", "智能制造", "现代信息系统"],
))
GROUP_LABEL = {"prior_industry": "行业", "prior_size": "资产规模", "prior_capital": "资本密集度",
               "prior_skill": "基期对应人员占比", "manufacturing": "制造业", "information": "信息软件业",
               "other": "其他行业", "low": "低", "middle": "中", "high": "高"}
TEAL, ORANGE = "#007F86", "#B2552F"


def clean_outcomes(panel):
    frame = panel.copy()
    for outcome in [*SHARES, "y_sales_share"]:
        quality = "q_education" if outcome == SHARES[0] else "q_occupation"
        frame[outcome] = frame[outcome].where(frame[quality].ne("conflict"))
    return frame


def result_rows(rows, question, spec, outcome, **metadata):
    for row in rows:
        yield {"question_id": question, "spec_id": spec, "outcome": outcome, **metadata, **row}


def adjust_fdr(frame, group):
    frame["q_value"] = np.nan
    groups = frame.loc[frame.p_value.notna()].groupby(group, dropna=False).groups
    for idx in groups.values():
        frame.loc[idx, "q_value"] = false_discovery_control(frame.loc[idx, "p_value"].to_numpy())
    return frame


def save_plot(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=165, bbox_inches="tight")
    plt.close(fig)


def technology(panel, config, tables, figures):
    frame = panel.copy()
    frame[DIRECTIONS] *= 10_000
    rows, support, joint_support, diagnostics = [], [], [], []
    for source, treatments, (a, b) in [("markers", TECHNOLOGY, ("x_ai", "x_cloud")),
                                       ("text", DIRECTIONS, ("x_dta", "x_im"))]:
        previous = align(frame, treatments, 1, "previous_")
        for outcome in [*OUTCOMES, GROWTH]:
            data = complete(previous, [outcome, *treatments, *LAG_CORE])
            for treatment in treatments:
                changes = data.groupby("stock_code")[treatment].nunique().gt(1)
                paired = data[f"previous_{treatment}"].notna()
                changed = paired & data[treatment].ne(data[f"previous_{treatment}"])
                support.append({"question_id": "Q3.2", "source": source, "outcome": outcome,
                                "treatment": treatment, "n_obs": len(data), "n_firms": len(changes),
                                "n_firms_with_variation": int(changes.sum()), "n_adjacent": int(paired.sum()),
                                "n_adjacent_change": int(changed.sum()),
                                "n_firms_adjacent_change": data.loc[changed, "stock_code"].nunique(),
                                "n_0_to_1": int((changed & data[treatment].eq(1)).sum()) if source == "markers" else np.nan,
                                "n_1_to_0": int((changed & data[treatment].eq(0)).sum()) if source == "markers" else np.nan})
                estimate = fit_linear(data, outcome, treatment, LAG_NUM, TWFE)
                rows.extend(result_rows(estimate, "Q3.2", "single_twfe", outcome, source=source,
                                        treatment=treatment, contrast=1.0 if source == "markers" else estimate[0]["iqr"]))
            if outcome == GROWTH:
                continue
            joint_sample = data.loc[data.stock_code.duplicated(keep=False)]
            within = absorb(joint_sample[[*treatments, *LAG_NUM]].to_numpy(dtype=float),
                            [pd.factorize(joint_sample[c])[0] for c in TWFE])
            features, controls = within[:, :len(treatments)], within[:, len(treatments):]
            residual = features - controls @ np.linalg.lstsq(controls, features, rcond=None)[0]
            norms = np.linalg.norm(residual, axis=0)
            normalized = np.divide(residual, norms, out=np.zeros_like(residual), where=norms > 1e-12)
            correlations = normalized.T @ normalized
            np.fill_diagonal(correlations, 0)
            joint_support.append({"question_id": "Q3.2", "source": source, "outcome": outcome,
                                  "n_obs": len(joint_sample), "n_firms": joint_sample.stock_code.nunique(),
                                  "n_binary_profiles": len(joint_sample[treatments].drop_duplicates()) if source == "markers" else np.nan,
                                  "n_two_or_more_positive": int(joint_sample[treatments].gt(0).sum(axis=1).ge(2).sum()),
                                  "max_abs_partial_correlation": np.abs(correlations).max(),
                                  "condition_number": np.linalg.cond(normalized)})
            joint = fit_linear(data, outcome, treatments, LAG_NUM, TWFE)
            for result in joint:
                term = result["term"]
                rows.extend(result_rows([result], "Q3.2", "joint_twfe", outcome, source=source,
                                        treatment=term, contrast=1.0 if source == "markers" else result["iqr"]))
            scales = data[[a, b]].quantile(.75) - data[[a, b]].quantile(.25) if source == "text" else {a: 1, b: 1}
            # The coefficient on the half-difference equals beta_a - beta_b at these units.
            data["contrast_difference"] = (data[a] / scales[a] - data[b] / scales[b]) / 2
            data["contrast_sum"] = (data[a] / scales[a] + data[b] / scales[b]) / 2
            others = [x for x in treatments if x not in (a, b)]
            estimate = fit_linear(data, outcome, "contrast_difference", ["contrast_sum", *others, *LAG_NUM], TWFE)
            rows.extend(result_rows(estimate, "Q3.2", "joint_contrast", outcome, source=source,
                                    treatment=f"{a} minus {b}", contrast=1.0, contrast_a=scales[a], contrast_b=scales[b]))
    pd.DataFrame(joint_support).to_csv(tables / "q3_2_joint_support.csv", index=False)
    # One predesignated relationship per focus technology on exact adjacent observations.
    for treatment, outcome in [("x_ai", SHARES[1]), ("x_cloud", SHARES[1]),
                               ("x_dta", SHARES[0]), ("x_im", SHARES[2])]:
        print(f"Q3.2 exact annual differences: {treatment}, {outcome}", flush=True)
        family = TECHNOLOGY if treatment in TECHNOLOGY else DIRECTIONS
        peers = [name for name in family if name != treatment]
        data = difference(frame, outcome, treatment, [*LAG_CORE, *peers])
        controls = [*LAG_CORE, *[f"prev_{x}" for x in LAG_CORE]]
        fd_controls = [f"delta_{x}" for x in LAG_NUM]
        # Match the linear control's industry and province transitions to the two-period nuisance sample.
        delta_categories = []
        for name in [f"lag1_{x}" for x in CATEGORICAL]:
            current = pd.get_dummies(data[name], prefix=name, dtype=float)
            prior = pd.get_dummies(data[f"prev_{name}"], prefix=name, dtype=float)
            delta_categories.append(current.subtract(prior, fill_value=0))
        delta = pd.concat(delta_categories, axis=1)
        delta = delta.loc[:, delta.ne(0).any(axis=0)]
        data = pd.concat([data, delta], axis=1)
        data = complete(data, [outcome, treatment, *controls, *fd_controls])
        peer_changes = [f"delta_{name}" for name in peers]
        fe = fit_linear(data, outcome, treatment, [*fd_controls, *delta], ("year",))
        joint_fd = fit_linear(data, outcome, treatment, [*fd_controls, *delta, *peer_changes], ("year",))
        dml, diagnostics_rows = fit_dml(data, outcome, treatment, [*controls, *peer_changes], "rf", config)
        source = "markers" if treatment in TECHNOLOGY else "text"
        for result, spec in [(fe[0], "focus_fd"), (joint_fd[0], "focus_joint_fd"), (dml, "focus_joint_fd_dml")]:
            contrast = 1.0 if source == "markers" or result["iqr"] == 0 else result["iqr"]
            rows.extend(result_rows([result], "Q3.2", spec, outcome, source=source, treatment=treatment,
                                    contrast=contrast))
        diagnostics.extend({"question_id": "Q3.2", "outcome": outcome, "treatment": treatment, **x}
                           for x in diagnostics_rows)
    estimates = adjust_fdr(pd.DataFrame(rows), ["source", "spec_id"])
    estimates["effect_scaled"] = 100 * estimates.estimate * estimates.contrast
    estimates["effect_ci_low"] = 100 * estimates.ci_low * estimates.contrast
    estimates["effect_ci_high"] = 100 * estimates.ci_high * estimates.contrast
    estimates["x_unit"] = np.where(estimates.source.eq("markers"), "marker 0 to 1", "mentions per 10,000 characters")
    estimates["y_unit"] = np.where(estimates.outcome.isin(SHARES), "percentage points", "log points x 100")
    estimates.to_csv(tables / "q3_2_estimates.csv", index=False)
    pd.DataFrame(support).to_csv(tables / "q3_2_support.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(tables / "q3_2_oof.csv", index=False)
    plot_technology(estimates, figures)


def plot_technology(estimates, figures):
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 4.8), layout="constrained")
    for ax, (source, treatments, title) in zip(axes, [
        ("markers", TECHNOLOGY, "技术标记从 0 到 1"), ("text", DIRECTIONS, "文本方向增加各自四分位距"),
    ]):
        select = estimates.query("source == @source and spec_id == 'joint_twfe' and outcome in @OUTCOMES")
        matrix = select.pivot(index="treatment", columns="outcome", values="effect_scaled").reindex(treatments)[OUTCOMES]
        q = select.pivot(index="treatment", columns="outcome", values="q_value").reindex(treatments)[OUTCOMES]
        threshold = np.nanmax(np.abs(matrix.to_numpy()))
        image = ax.imshow(matrix, cmap="RdBu_r", vmin=-threshold, vmax=threshold, aspect="auto")
        for i, j in np.ndindex(matrix.shape):
            value = matrix.iat[i, j]
            label = f"{value:.2f}{'·' if q.iat[i, j] < .05 else ''}" if np.isfinite(value) else "支持不足"
            ax.text(j, i, label, ha="center", va="center", fontsize=9,
                    color="white" if abs(value) > .65 * threshold else "#183244")
        sample_sizes = select.groupby("outcome").n_obs.first()
        ax.set_xticks(range(len(OUTCOMES)), [f"{LABELS[x]}\n{sample_sizes[x]:,} 条" for x in OUTCOMES],
                      rotation=24, ha="right")
        ax.set_yticks(range(len(treatments)), [LABELS[x] for x in treatments])
        ax.set_title(title)
        fig.colorbar(image, ax=ax, shrink=.65)
    fig.suptitle("不同技术披露与就业结构的企业内关系（控制同源其他类别）")
    fig.supxlabel("A股 2015–2023 财年  |  占比为百分点，就业对数乘100  |  · BH-FDR q < 0.05")
    save_plot(fig, figures / "q3_2_technology")


def annual_tercile(values, years):
    rank = values.groupby(years).rank(method="average", pct=True)
    return pd.cut(rank, [0, 1 / 3, 2 / 3, 1], labels=["low", "middle", "high"]).astype("string")


def prepare_heterogeneity(panel):
    panel = clean_outcomes(panel)
    data = align(panel, ["D", *SHARES[:2]], 1, "prev_")
    code = data.lag1_z_industry.str[0]
    data["prior_industry"] = code.map({"C": "manufacturing", "I": "information"}).fillna("other")
    data["prior_size"] = annual_tercile(data.lag1_z_size, data.year - 1)
    data["prior_capital"] = annual_tercile(data.lag1_z_capital_intensity, data.year - 1)
    groups = ["prior_industry", "prior_size", "prior_capital", "prior_skill"]
    for outcome in SHARES[:2]:
        work = data.copy()
        change = f"change_{outcome}"
        work[change] = work[outcome] - work[f"prev_{outcome}"]
        work["prior_skill"] = annual_tercile(work[f"prev_{outcome}"], work.year - 1)
        controls = [*LAG_CORE, "prev_D", f"prev_{outcome}"]
        yield outcome, complete(work, [change, "D", *controls, *groups]), controls, groups


def heterogeneity(panel, tables, figures):
    rows, support, strata = [], [], []
    for outcome, frame, controls, groups in prepare_heterogeneity(panel):
        change = f"change_{outcome}"
        numeric = [*LAG_NUM, "prev_D", f"prev_{outcome}"]
        for group in groups:
            quantiles = frame.groupby(group).D.quantile([.05, .95]).unstack()
            bottom, top = quantiles[.05].max(), quantiles[.95].min()
            trimmed = frame.loc[frame.D.between(bottom, top)].copy()
            names = (["manufacturing", "information", "other"] if group == "prior_industry" else
                     ["low", "middle", "high"])
            first, target = names[0], names[1] if group == "prior_industry" else names[2]
            if group == "prior_size":
                first, target = target, first
            for name in names:
                subset = frame.loc[frame[group].eq(name)]
                valid = trimmed.loc[trimmed[group].eq(name)]
                support.append({"question_id": "Q3.3", "outcome": outcome, "moderator": group, "group": name,
                                "p05": quantiles.loc[name, .05], "p95": quantiles.loc[name, .95],
                                "n_obs": len(subset), "n_firms": subset.stock_code.nunique(),
                                "common_low": bottom, "common_high": top, "common_n_obs": len(valid),
                                "common_n_firms": valid.stock_code.nunique(), "common_d_sd": valid.D.std()})
                for (year, sector), block in valid.groupby(["year", "prior_industry"]):
                    if len(block) >= 20:
                        strata.append({"question_id": "Q3.3", "outcome": outcome, "moderator": group, "group": name,
                                       "year": year, "prior_industry": sector, "n_obs": len(block),
                                       "n_firms": block.stock_code.nunique()})
                trimmed[f"slope_{name}"] = trimmed.D * trimmed[group].eq(name).astype(float)
            slope_columns = [f"slope_{name}" for name in names]
            main = pd.get_dummies(trimmed[group], prefix="group", dtype=float).drop(columns=f"group_{first}")
            trimmed = trimmed.join(main)
            slopes = fit_linear(trimmed, change, slope_columns, [*numeric, *main], TWFE)
            for name, estimate in zip(names, slopes):
                rows.extend(result_rows([estimate], "Q3.3", "group_slope", outcome, moderator=group, group=name))
            trimmed["group_slope_diff"] = (trimmed[f"slope_{target}"] - trimmed[f"slope_{first}"]) / 2
            trimmed["group_slope_sum"] = (trimmed[f"slope_{target}"] + trimmed[f"slope_{first}"]) / 2
            other = [f"slope_{x}" for x in names if x not in (first, target)]
            contrast = fit_linear(trimmed, change, "group_slope_diff", ["group_slope_sum", *other, *numeric, *main], TWFE)
            rows.extend(result_rows(contrast, "Q3.3", "group_contrast", outcome, moderator=group, group=f"{target} minus {first}"))
    estimates = adjust_fdr(pd.DataFrame(rows), ["spec_id"])
    for item in ["estimate", "ci_low", "ci_high"]:
        estimates[f"{item}_pp_per_10"] = 1000 * estimates[item]
    estimates.to_csv(tables / "q3_3_interactions.csv", index=False)
    pd.DataFrame(support).to_csv(tables / "q3_3_support.csv", index=False)
    pd.DataFrame(strata).to_csv(tables / "q3_3_support_by_year_industry.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.1), sharey=True, layout="constrained")
    for ax, outcome in zip(axes, SHARES):
        d = estimates.query("outcome == @outcome and spec_id == 'group_slope'")
        pos = np.arange(len(d))
        ax.errorbar(1000 * d.estimate, pos, xerr=1000 * np.vstack([d.estimate - d.ci_low, d.ci_high - d.estimate]),
                    fmt="o", color=TEAL, capsize=3)
        ax.set_yticks(pos, labels=[f"{GROUP_LABEL[g]} · {GROUP_LABEL[n]}" for g, n in zip(d.moderator, d.group)])
        ax.axvline(0, color="#536570", linewidth=.8)
        ax.set_title(LABELS[outcome])
        ax.set_xlabel("占比变化（百分点）")
        ax.grid(axis="x", alpha=.25)
    axes[0].invert_yaxis()
    fig.suptitle("数字化与就业结构变化的企业分组关系")
    fig.supxlabel("当年综合指数 +10 点 · 组间共同支持 · 企业和年度固定效应，企业聚类 95% 区间")
    save_plot(fig, figures / "q3_3_heterogeneity_interactions")


def dynamics(panel, tables, figures):
    frame = panel.copy()
    for h in [1, 2]:
        frame = align(frame, [*OUTCOMES, GROWTH, "_annual_public"], -h, f"h{h}_")
    frame = align(frame, [*OUTCOMES, GROWTH], 1, "base_")
    rows, timing = [], []
    for outcome in [*OUTCOMES, GROWTH]:
        columns = [outcome, f"h1_{outcome}", f"h2_{outcome}"]
        core = ["D", *LAG_CORE]
        common = complete(frame, [*core, *columns])
        text_original = complete(frame, ["D_text", *LAG_CORE, *columns])
        measurement_common = complete(common, ["D_text"])
        cumulative = complete(frame, [*core, *columns, f"base_{outcome}"]) if outcome in OUTCOMES else None
        for h, target in enumerate(columns):
            largest = complete(frame, [*core, target])
            result_date = "_annual_public" if h == 0 else f"h{h}__annual_public"
            for sample, data in [("horizon_available", largest), ("all_horizons", common)]:
                estimate = fit_linear(data, target, "D", LAG_NUM, TWFE)
                spec = "annual_growth" if outcome == GROWTH else "level"
                rows.extend(result_rows(estimate, "Q3.4", spec, outcome, sample=sample, horizon=h))
                treatment_year_end = pd.to_datetime(data.year.astype(str) + "-12-31")
                result_year_end = pd.to_datetime((data.year + h).astype(str) + "-12-31")
                timing.append({"question_id": "Q3.4", "sample": sample, "outcome": outcome, "horizon": h,
                               "n_obs": len(data), "n_firms": data.stock_code.nunique(),
                               "first_treatment_fy": data.year.min(), "last_treatment_fy": data.year.max(),
                               "first_outcome_fy": data.year.min() + h, "last_outcome_fy": data.year.max() + h,
                               "n_treatment_date_known": int(data._annual_public.notna().sum()),
                               "n_treatment_disclosed_by_t_end": int(data._annual_public.le(treatment_year_end).sum()),
                               "n_treatment_disclosed_by_outcome_fy_end": int(data._annual_public.le(result_year_end).sum()),
                               "n_treatment_before_outcome_disclosure": int(data._annual_public.lt(data[result_date]).sum()),
                               "n_historical_annual_disclosure_before_treatment": int(data.lag1__annual_public.lt(data._annual_public).sum())})
            if cumulative is not None:
                cumulative["cumulative"] = cumulative[target] - cumulative[f"base_{outcome}"]
                estimate = fit_linear(cumulative, "cumulative", "D", LAG_NUM, TWFE)
                rows.extend(result_rows(estimate, "Q3.4", "cumulative_from_t_minus_1", outcome,
                                        sample="all_horizons_and_baseline", horizon=h))
            if h:
                # Joint clustered test via linearity on exactly the same firms, years and regressors.
                change = common.assign(horizon_difference=common[target] - common[outcome])
                estimate = fit_linear(change, "horizon_difference", "D", LAG_NUM, TWFE)
                rows.extend(result_rows(estimate, "Q3.4", "slope_difference_vs_h0", outcome, sample="all_horizons", horizon=h))
            if h == 2:
                change = common.assign(horizon_difference=common[target] - common[columns[1]])
                estimate = fit_linear(change, "horizon_difference", "D", LAG_NUM, TWFE)
                rows.extend(result_rows(estimate, "Q3.4", "slope_difference_h2_vs_h1", outcome,
                                        sample="all_horizons", horizon=h))
            for measurement, treatment, data in (
                ("text_original", "D_text", text_original), ("text_common", "D_text", measurement_common),
                ("composite_common", "D", measurement_common),
            ):
                estimate = fit_linear(data, target, treatment, LAG_NUM, TWFE)
                rows.extend(result_rows(estimate, "Q3.4", "measurement_comparison", outcome,
                                        sample=measurement, horizon=h))
    lead = complete(frame, ["base_" + GROWTH, "D", *LAG_CORE])
    estimate = fit_linear(lead, "base_" + GROWTH, "D", LAG_NUM, TWFE)
    rows.extend(result_rows(estimate, "Q3.4", "current_d_vs_past_growth", GROWTH, sample="prior_growth", horizon=-1))
    estimates = pd.DataFrame(rows)
    estimates["multiplicity_family"] = estimates.spec_id.mask(
        estimates.spec_id.str.startswith("slope_difference"), "horizon_contrasts",
    )
    estimates = adjust_fdr(estimates, ["multiplicity_family", "sample"])
    estimates["x_unit"] = np.where(estimates.term.eq("D_text"), "mentions per 10,000 characters", "composite points")
    estimates["x_step"] = np.where(estimates.term.eq("D_text"), 1, 10)
    estimates["y_unit"] = np.where(estimates.outcome.isin(SHARES), "percentage points", "log points x 100")
    for item in ["estimate", "ci_low", "ci_high"]:
        estimates[f"{item}_display"] = 100 * estimates.x_step * estimates[item]
    estimates.to_csv(tables / "q3_4_estimates.csv", index=False)
    pd.DataFrame(timing).to_csv(tables / "q3_4_disclosure.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(9.3, 6.7), layout="constrained")
    for ax, outcome in zip(axes.flat, OUTCOMES):
        for spec, sample, label, color, offset in [
            ("level", "all_horizons", "期末水平", TEAL, -.06),
            ("cumulative_from_t_minus_1", "all_horizons_and_baseline", "自处理前一年的累计变化", ORANGE, .06),
        ]:
            subset = estimates.query("outcome == @outcome and spec_id == @spec and sample == @sample")
            ax.errorbar(subset.horizon + offset, subset.estimate_display,
                        yerr=np.vstack([subset.estimate_display - subset.ci_low_display,
                                        subset.ci_high_display - subset.estimate_display]),
                        label=label, color=color, fmt="o-", capsize=3)
        ax.axhline(0, color="#536570", linewidth=.8)
        ax.grid(axis="y", alpha=.25)
        level_n = estimates.query("outcome == @outcome and spec_id == 'level' and sample == 'all_horizons'").n_obs.iloc[0]
        ax.set_title(f"{LABELS[outcome]}（水平共同样本 {level_n:,} 条）")
        ax.set_ylabel("对数点×100" if outcome == "E" else "百分点")
        ax.set_xticks([0, 1, 2], ["同年", "一年后", "两年后"])
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle("数字化与不同期限的就业关系")
    fig.supxlabel("综合指数 +10 点 · 各期限使用共同样本 · 企业和年度固定效应，企业聚类 95% 区间")
    save_plot(fig, figures / "q3_4_horizons")


CHANNELS = {
    "z_rd_investment_intensity": ("研发投入率", [*SHARES[:2]], ["_rd_public", "_income_public"]),
    "z_capex_ratio": ("资本支出率", [SHARES[2], SHARES[1], "E"], ["_cashflow_public", "_balancesheet_public"]),
    "z_growth": ("营业收入增长", [GROWTH, "y_sales_share"], ["_income_public"]),
    "z_labor_cost_ratio": ("劳动现金支出率", ["E", SHARES[1]], ["_cashflow_public", "_income_public"]),
    "z_rd_intensity": ("研发费用率", [*SHARES[:2]], ["_rd_expense_public", "_income_public"]),
}


def mechanisms(panel, history, tables, figures):
    outcomes = list(dict.fromkeys(y for _, outcomes, _ in CHANNELS.values() for y in outcomes))
    frame = align(panel, [*outcomes, "_annual_public"], -2, "out_")
    # Keep mechanism years in the formal panel and source version dates from the financial extract.
    dates = sorted({date for _, _, columns in CHANNELS.values() for date in columns})
    capital_fields = ["z_capex", "z_total_assets"]
    mechanism = panel[KEY + [*CHANNELS, *capital_fields, "q_financial"]].merge(history[KEY + dates], on=KEY, how="left",
                                                             validate="one_to_one")
    mechanism.loc[mechanism.q_financial.eq("conflict"), [*CHANNELS, *capital_fields]] = np.nan
    for field, (_, _, columns) in CHANNELS.items():
        mechanism[f"date_{field}"] = mechanism[columns].max(axis=1).where(mechanism[columns].notna().all(axis=1))
    frame = frame.merge(mechanism[KEY + list(CHANNELS) + capital_fields + [f"date_{x}" for x in CHANNELS]]
                        .rename(columns={x: f"mid_{x}" for x in [*CHANNELS, *capital_fields]})
                        .assign(year=lambda x: x.year - 1), on=KEY, how="left", validate="one_to_one")
    rows, timing, coverage, overlap = [], [], [], []
    for field, (label, outcomes, _) in CHANNELS.items():
        middle = f"mid_{field}"
        for outcome in outcomes:
            target = f"out_{outcome}"
            baseline = complete(frame, ["D", target, *LAG_CORE])
            data = complete(baseline, [middle])
            if field == "z_rd_intensity":
                # Common late-year sample for the two distinct R&D proxies.
                data = complete(data.loc[data.year.ge(2017)], ["mid_z_rd_investment_intensity"])
            strict = data._annual_public.lt(data[f"date_{field}"]) & data[f"date_{field}"].lt(data.out__annual_public)
            timing.append({"question_id": "Q3.5", "mechanism": field, "outcome": outcome,
                           "baseline_n_obs": len(baseline), "n_obs": len(data), "n_firms": data.stock_code.nunique(),
                           "treatment_first_fy": data.year.min(), "treatment_last_fy": data.year.max(),
                           "n_mechanism_date_known": int(data[f"date_{field}"].notna().sum()),
                           "n_treatment_before_mechanism": int(data._annual_public.lt(data[f"date_{field}"]).sum()),
                           "n_mechanism_before_outcome": int(data[f"date_{field}"].lt(data.out__annual_public).sum()),
                           "n_all_dates_in_strict_order": int(strict.sum()),
                           "n_all_dates_in_strict_order_firms": data.loc[strict, "stock_code"].nunique()})
            for financial in [True, False]:
                before = baseline.loc[baseline.is_financial.eq(financial)]
                after = data.loc[data.is_financial.eq(financial)]
                if len(before) >= 20:
                    coverage.append({"question_id": "Q3.5", "mechanism": field, "outcome": outcome,
                                     "financial": financial, "baseline_n_obs": len(before), "complete_n_obs": len(after),
                                     "complete_n_firms": after.stock_code.nunique(),
                                     "p01": after[middle].quantile(.01) if len(after) >= 20 else np.nan,
                                     "p50": after[middle].quantile(.50) if len(after) >= 20 else np.nan,
                                     "p99": after[middle].quantile(.99) if len(after) >= 20 else np.nan})
            samples = [("fiscal_main", data), ("strict_disclosure_order", data.loc[strict].copy())]
            if field == "z_rd_intensity":
                samples = [("rd_common_2017_onward", data)]
            if field == "z_rd_investment_intensity":
                peer = complete(data.loc[data.year.ge(2017)], ["mid_z_rd_intensity"])
                samples.append(("rd_common_2017_onward", peer))
            if field == "z_capex_ratio":
                capital = complete(data, ["x_digital_no_asset", "mid_z_capex", "mid_z_total_assets"])
                capital["capex_log_amount"] = np.log1p(capital.mid_z_capex)
                for variable, treatment in [(middle, "D"), (middle, "x_digital_no_asset"),
                                            ("capex_log_amount", "D"), ("capex_log_amount", "x_digital_no_asset")]:
                    first = fit_linear(capital, variable, treatment, LAG_NUM, TWFE)
                    second = fit_linear(capital, target, [treatment, variable], LAG_NUM, TWFE)
                    iqr = capital[variable].quantile(.75) - capital[variable].quantile(.25)
                    for path, estimate in zip(["a_D_to_M", "b_D_to_Y_given_M", "c_M_to_Y_given_D"], first + second):
                        rows.extend(result_rows([estimate], "Q3.5", path, outcome, mechanism=field,
                                                mechanism_label=label, sample="capital_common",
                                                scale="log_amount" if variable == "capex_log_amount" else "raw",
                                                measurement=treatment, mechanism_iqr=iqr))
                for variable in [middle, "capex_log_amount", "mid_z_total_assets"]:
                    values = capital[["x_asset_score", "x_intangible_assets", variable]].corr(method="spearman")
                    overlap.append(dict(outcome=outcome, variable=variable, n_obs=len(capital),
                                        n_firms=capital.stock_code.nunique(),
                                        spearman_asset_score=values.iloc[0, 2],
                                        spearman_intangible_assets=values.iloc[1, 2]))
            for sample, subset in samples:
                rows.extend(result_rows(fit_linear(subset, target, "D", LAG_NUM, TWFE),
                                        "Q3.5", "baseline_D_to_Y", outcome, mechanism=field,
                                        mechanism_label=label, sample=sample, scale="raw"))
                transforms = ["raw", "asinh"] if sample == "fiscal_main" else ["raw"]
                for scale in transforms:
                    variable = middle
                    if scale == "asinh":
                        variable = "asinh_ratio"
                        subset[variable] = np.arcsinh(100 * subset[middle])
                    first = fit_linear(subset, variable, "D", LAG_NUM, TWFE)
                    second = fit_linear(subset, target, ["D", variable], LAG_NUM, TWFE)
                    iqr = subset[variable].quantile(.75) - subset[variable].quantile(.25)
                    for path, estimate in zip(["a_D_to_M", "b_D_to_Y_given_M", "c_M_to_Y_given_D"], first + second):
                        rows.extend(result_rows([estimate], "Q3.5", path, outcome, mechanism=field,
                                                mechanism_label=label, sample=sample, scale=scale, mechanism_iqr=iqr))
    estimates = adjust_fdr(pd.DataFrame(rows), ["spec_id", "sample", "scale"])
    estimates["measurement"] = estimates.measurement.fillna("D")
    channel_y = estimates.spec_id.eq("a_D_to_M")
    channel_x = estimates.spec_id.eq("c_M_to_Y_given_D")
    estimates["x_step"] = np.where(channel_x, estimates.mechanism_iqr.fillna(0), 10)
    estimates["x_unit"] = np.select(
        [channel_x & estimates.scale.eq("raw"), channel_x & estimates.scale.eq("log_amount"), channel_x],
        ["channel ratio as a decimal", "log(1 + yuan)", "asinh(100 x ratio)"],
        default="composite points",
    )
    estimates["y_unit"] = np.select(
        [channel_y & estimates.scale.eq("raw"), channel_y & estimates.scale.eq("log_amount"), channel_y,
         estimates.outcome.isin([*SHARES, "y_sales_share"])],
        ["percentage points", "log(1 + yuan) x 100", "asinh(100 x ratio)", "percentage points"],
        default="log points x 100",
    )
    display_scale = np.where(channel_y & estimates.scale.eq("asinh"), 1, 100)
    for item in ["estimate", "ci_low", "ci_high"]:
        estimates[f"{item}_display"] = display_scale * estimates.x_step * estimates[item]
    estimates.to_csv(tables / "q3_5_estimates.csv", index=False)
    path_keys = ["outcome", "mechanism", "mechanism_label", "sample", "scale", "measurement",
                 "n_obs", "n_firms", "sample_hash"]
    path_values = ["x_step", "x_unit", "y_unit", "estimate_display", "ci_low_display", "ci_high_display", "q_value"]
    first = estimates.loc[estimates.spec_id.eq("a_D_to_M"), path_keys + path_values]
    second = estimates.loc[estimates.spec_id.eq("c_M_to_Y_given_D"), path_keys + path_values]
    first.merge(second, on=path_keys, suffixes=("_D_to_channel", "_channel_to_Y"), validate="one_to_one").to_csv(
        tables / "q3_5_paths.csv", index=False,
    )
    pd.DataFrame(timing).to_csv(tables / "q3_5_disclosure.csv", index=False)
    pd.DataFrame(coverage).to_csv(tables / "q3_5_coverage.csv", index=False)
    pd.DataFrame(overlap).to_csv(tables / "q3_5_capital_overlap.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.6), sharey=True, layout="constrained")
    for ax, path, title in zip(axes, ["a_D_to_M", "c_M_to_Y_given_D"],
                               ["数字化与下一年机制指标", "机制指标与两年后的就业结果"]):
        d = estimates.query("spec_id == @path and sample == 'fiscal_main' and scale == 'raw'").copy()
        scale = 10 / d.mechanism_iqr if path == "a_D_to_M" else 100 * d.mechanism_iqr
        pos = np.arange(len(d))
        ax.errorbar(d.estimate * scale, pos, xerr=np.vstack([(d.estimate - d.ci_low) * scale,
                    (d.ci_high - d.estimate) * scale]), fmt="o", color=TEAL, capsize=3)
        ax.set_yticks(pos, labels=[f"{m} · {LABELS[y]}（{n:,} 条）" for m, y, n in
                                  zip(d.mechanism_label, d.outcome, d.n_obs)])
        ax.axvline(0, color="#536570", linewidth=.8)
        ax.set_title(title)
        ax.grid(axis="x", alpha=.25)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("综合指数 +10 点对应的渠道指标四分位距倍数")
    axes[1].set_xlabel("机制指标 +1 四分位距 · 百分点或对数点×100")
    fig.suptitle("四条候选渠道的分阶段财年关系")
    fig.supxlabel("A股 2015–2023 财年  |  每行两段关系使用同一有效样本  |  企业聚类 95% 区间")
    save_plot(fig, figures / "q3_5_mechanisms")


def run(panel, history, config, tables, figures):
    panel = clean_outcomes(panel)
    technology(panel, config, tables, figures)
    heterogeneity(panel, tables, figures)
    dynamics(panel, tables, figures)
    mechanisms(panel, history, tables, figures)
