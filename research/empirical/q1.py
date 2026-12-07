"""Employment levels, employment growth, and comparable measurement checks."""

import numpy as np
import pandas as pd

from .common import CORE, NUMERIC, complete, difference, fit_dml, fit_linear


MEASURES = {
    "D": ("x_digital_composite", "指数点", 10.),
    "D_text": ("x_text_intensity", "次/万中文字符", 1.),
    "breadth": ("x_tech_breadth", "类", 1.),
    "asset_pp": ("x_digital_asset_share", "百分点", 10.),
    "entropy": ("x_dt_zhao", "指数点", .01),
    "x_digital_no_text": ("x_digital_no_text", "指数点", 10.),
    "x_digital_no_tech": ("x_digital_no_tech", "指数点", 10.),
    "x_digital_no_asset": ("x_digital_no_asset", "指数点", 10.),
    "asset_log": ("ln(1+x_digital_assets/1000000)", "对数点", 1.),
    "asset_total_pp": ("x_digital_asset_intensity", "百分点", 1.),
}
DIMENSIONS = ["D_text", "breadth", "asset_pp"]
LEAVE_ONE = ["x_digital_no_text", "x_digital_no_tech", "x_digital_no_asset"]
ASSET_MEASURES = ["asset_log", "asset_pp", "asset_total_pp"]
LAG_CORE = [f"lag1_{field}" for field in CORE]
LAG_NUMERIC = [f"lag1_{field}" for field in NUMERIC]
TWFE = ("stock_code", "year")
BASELINE = "first_round_text"
SHARED_TEXT = "common_text"
SHARED_D = "common_composite"
DIMENSION = "common_dimension"


def write_table(frame, path):
    pd.DataFrame(frame).to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g", lineterminator="\n")


def describe_size(level, tables):
    groups = level.assign(group=level.groupby("year")["D"].transform(
        lambda scores: 1 + pd.qcut(scores, 5, labels=False, duplicates="drop")
    ))

    def summarize(grouped):
        return grouped.agg(
            n_obs=("D", "size"), n_firms=("stock_code", "nunique"),
            dose_min=("D", "min"), dose_median=("D", "median"), dose_max=("D", "max"),
            mean_log_employment=("E", "mean"), median_employment=("y_employees", "median"),
            employee_p10=("y_employees", lambda x: x.quantile(.1)),
            employee_p25=("y_employees", lambda x: x.quantile(.25)),
            employee_p75=("y_employees", lambda x: x.quantile(.75)),
            employee_p90=("y_employees", lambda x: x.quantile(.9)),
        ).reset_index()

    write_table(summarize(groups.groupby(["year", "group"], sort=True)), tables / "q1_groups.csv")
    pooled = summarize(groups.groupby("group", sort=True))
    write_table(pooled, tables / "q1_bins.csv")
    return pooled


def employment_effect(value, differenced):
    return 100 * (value if differenced else np.expm1(value))


def plot_results(estimates, dose, figures):
    import matplotlib.pyplot as plt

    def save(fig, filename):
        fig.savefig(figures / filename, dpi=180, facecolor="white", bbox_inches="tight")
        plt.close(fig)

    fig, (curve, density) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, height_ratios=[2.5, 1])
    curve.plot(dose.dose_median, dose.median_employment, color="#007F86", marker="o", ms=5)
    curve.fill_between(dose.dose_median, dose.employee_p25, dose.employee_p75,
                       alpha=.17, color="#007F86", label="员工人数第 25—75 百分位")
    curve.legend(loc="upper left", frameon=False)
    curve.set_ylabel("期末员工人数中位数（人）")
    curve.set_title("数字化综合得分与企业就业规模", loc="left")
    density.vlines(dose.dose_median, 0, dose.n_obs, color="#38649A", linewidth=3)
    density.set(xlabel="同年五分组内综合得分中位数（指数点）", ylabel="企业年度数")
    density.text(0, -.51, f"2015—2023 年 A 股 · 每年分组后合并 · {dose.n_obs.sum():,} 条有效记录",
                 transform=density.transAxes)
    fig.tight_layout()
    save(fig, "q1_1_bins.png")

    def whiskers(ax, items, title, unit):
        names, labels = zip(*items)
        rows = estimates.set_index("spec_id").loc[list(names)]
        positions = np.arange(len(rows))
        point = rows.effect_value.to_numpy()
        bounds = [point - rows.effect_ci_low, rows.effect_ci_high - point]
        ax.errorbar(point, positions, xerr=bounds, fmt="o", color="#007F86", capsize=3)
        ax.set(yticks=positions, yticklabels=labels, xlabel=unit)
        ax.set_title(title, loc="left")
        ax.axvline(0, color="#536570", linewidth=.75)
        ax.invert_yaxis()
        ax.grid(axis="x", color="#DCE5E9", linewidth=.65)

    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    nlevel = int(estimates.loc[estimates.spec_id.eq("level_year"), "n_obs"].iloc[0])
    whiskers(ax, [("level_year", "年度效应"), ("level_size", "加入上期资产规模"),
                  ("level_industry", "再加入上期行业"), ("level_controls", "完整历史控制"),
                  ("level_lasso", "DML · LASSO"), ("level_rf", "DML · 随机森林")],
             f"企业之间的就业规模差异 · {nlevel:,} 条企业年度（95% 区间）",
             "综合得分每高 10 点的就业规模差异（%）")
    save(fig, "q1_2_levels.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    nwithin = int(estimates.loc[estimates.spec_id.eq("panel_twfe"), "n_obs"].iloc[0])
    nfd = int(estimates.loc[estimates.spec_id.eq("panel_fd"), "n_obs"].iloc[0])
    whiskers(axes[0], [("panel_year", "年度效应"), ("panel_controls", "完整历史控制"),
                       ("panel_twfe", "企业与年度固定效应")],
             f"企业年度 · {nwithin:,} 条", "就业规模差异（%）")
    whiskers(axes[1], [("panel_fd", "线性一阶差分"), ("panel_lasso", "差分 DML · LASSO"),
                       ("panel_rf", "差分 DML · 随机森林")],
             f"相邻年度 · {nfd:,} 对", "就业对数增长差异（×100）")
    fig.suptitle("综合指数水平或年度增幅每高 10 点的就业差异（企业聚类 95% 区间）")
    save(fig, "q1_3_panel.png")


def repeated(frame):
    return frame.loc[frame.stock_code.duplicated(keep=False)].reset_index(drop=True)


def run(panel, history, config, tables, figures):
    estimates, diagnostics, samples = [], [], []

    def log_sample(sample_id, frame, before, rule):
        sizes = frame.groupby("stock_code").size()
        samples.append({"sample_id": sample_id, "n_start": len(before), "n_obs": len(frame),
                        "n_firms": len(sizes), "n_singleton": int(sizes.eq(1).sum()),
                        "year_min": frame.year.min(), "year_max": frame.year.max(), "rule": rule})
        return frame

    def record(row, question, spec, sample_id, estimator, controls, effects, learner="", differenced=False,
               comparison="", stage=""):
        field, treatment_unit, scale = MEASURES[row["term"]]
        iqr = row.get("iqr", np.nan)
        estimates.append({**row, "question_id": question, "estimate_id": f"{spec}-{row['term']}", "spec_id": spec,
                          "sample_id": sample_id, "estimator": estimator, "learner": learner,
                          "comparison_id": comparison, "comparison_stage": stage,
                          "period": "相邻财年差分" if differenced else "同期财年",
                          "treatment": f"Δ{field}" if differenced else field, "treatment_unit": treatment_unit,
                          "outcome": "y_employees_log_growth" if differenced else "ln(y_employees)",
                          "control_set": " + ".join(controls), "fixed_effects": " + ".join(effects),
                          "contrast_value": scale, "effect_unit": "对数增长×100" if differenced else "%",
                          "effect_value": employment_effect(row.get("estimate", np.nan) * scale, differenced),
                          "effect_ci_low": employment_effect(row.get("ci_low", np.nan) * scale, differenced),
                          "effect_ci_high": employment_effect(row.get("ci_high", np.nan) * scale, differenced),
                          "effect_at_iqr": employment_effect(row.get("estimate", np.nan) * iqr, differenced),
                          "effect_at_iqr_ci_low": employment_effect(row.get("ci_low", np.nan) * iqr, differenced),
                          "effect_at_iqr_ci_high": employment_effect(row.get("ci_high", np.nan) * iqr, differenced)})

    def linear(frame, question, spec, sample_id, d="D", controls=(), effects=("year",), differenced=False,
               comparison="", stage=""):
        estimator = "FD" if differenced else "TWFE" if "stock_code" in effects else "OLS"
        result = fit_linear(frame, "E", d, controls, effects)
        record(result[0], question, spec, sample_id, estimator, controls, effects, differenced=differenced,
               comparison=comparison, stage=stage)

    def dml(frame, question, spec, sample_id, d, learner, controls, differenced=False, comparison="", stage=""):
        row, metrics = fit_dml(frame, "E", d, controls, learner, config)
        record(row, question, spec, sample_id, "FD-DML" if differenced else "DML", controls, ("year",),
               learner, differenced, comparison, stage)
        diagnostics.extend({**item, "question_id": question, "spec_id": spec, "sample_id": sample_id,
                            "treatment": MEASURES[d][0]} for item in metrics)

    raw = panel.assign(breadth=panel.x_tech_breadth, entropy=panel.x_dt_zhao,
                       asset_pp=100 * panel.x_digital_asset_share.where(panel.q_digital_asset.ne("conflict")))
    text = log_sample("original_text", complete(raw, ["E", "D_text"]), raw, "就业和第一轮文本强度有效")
    common = log_sample("composite_observed", complete(raw, ["E", "D"]), raw, "就业和三维综合指数有效")
    dose = describe_size(common, tables)
    for spec, effects in (("raw", ()), ("annual", ("year",))):
        linear(text, "Q1.1", f"{spec}_original_text", "original_text", "D_text", effects=effects,
               comparison=spec, stage=BASELINE)
        for term in ["D", *DIMENSIONS]:
            stage = SHARED_D if term == "D" else SHARED_TEXT if term == "D_text" else DIMENSION
            linear(common, "Q1.1", f"{spec}_{term}", "composite_observed", term, effects=effects,
                   comparison=spec, stage=stage)
    entropy_pair = log_sample("entropy_composite", complete(common, ["entropy"]), common, "综合指数和文本熵值均有效")
    for term in ("D", "entropy"):
        linear(entropy_pair, "Q1.1", f"annual_entropy_{term}", "entropy_composite", term)

    original_levels = log_sample("original_text_controls", complete(text, LAG_CORE), text,
                                 "第一轮文本样本，上一财年核心控制完整")
    levels = log_sample("historic_controls", complete(common, LAG_CORE), common, "上一财年十项核心控制完整")
    stages = [(original_levels, "original_text_controls", "D_text", BASELINE),
              (levels, "historic_controls", "D_text", SHARED_TEXT),
              (levels, "historic_controls", "D", SHARED_D)]
    for frame, sample_id, term, stage in stages:
        suffix = "" if stage == SHARED_D else f"_{stage}"
        for model, controls, effects in (
            ("raw", [], ()), ("year", [], ("year",)), ("size", ["lag1_z_size"], ("year",)),
            ("industry", ["lag1_z_size", "lag1_z_industry"], ("year",)),
            ("controls", LAG_CORE, ("year",)),
        ):
            linear(frame, "Q1.2", f"level_{model}{suffix}", sample_id, term, controls, effects,
                   comparison=f"level_{model}", stage=stage)
        for learner in ("lasso", "rf"):
            dml(frame, "Q1.2", f"level_{learner}{suffix}", sample_id, term, learner, LAG_CORE,
                comparison=f"level_{learner}", stage=stage)
    for term in DIMENSIONS[1:] + LEAVE_ONE:
        linear(levels, "Q1.2", f"level_controls_{term}", "historic_controls", term, LAG_CORE,
               comparison="level_controls", stage=DIMENSION if term in DIMENSIONS else "leave_one_out")

    original_within = log_sample("original_text_repeated", repeated(original_levels), original_levels,
                                 "第一轮历史控制样本中的重复企业")
    within = log_sample("repeated_firms", repeated(levels), levels, "至少两条有效企业年度观测")
    linear(within, "Q1.3", "panel_year", "repeated_firms")
    linear(within, "Q1.3", "panel_controls", "repeated_firms", controls=LAG_CORE)
    linear(original_within, "Q1.3", "panel_twfe_original_text", "original_text_repeated", "D_text",
           LAG_NUMERIC, TWFE, comparison="panel_twfe", stage=BASELINE)
    for term in ["D", *DIMENSIONS, *LEAVE_ONE]:
        stage = (SHARED_D if term == "D" else SHARED_TEXT if term == "D_text"
                 else DIMENSION if term in DIMENSIONS else "leave_one_out")
        spec = "panel_twfe" if term == "D" else f"panel_twfe_{term}"
        linear(within, "Q1.3", spec, "repeated_firms", term, LAG_NUMERIC, TWFE,
               comparison="panel_twfe", stage=stage)

    fd_controls = [f"delta_{field}" for field in LAG_NUMERIC]
    dml_controls = [*LAG_NUMERIC, *[f"prev_{field}" for field in LAG_NUMERIC]]
    original_changes = log_sample("original_text_adjacent", difference(original_levels, "E", "D_text", LAG_NUMERIC),
                                  original_levels, "第一轮文本控制完整样本的相邻财年")
    alternatives = [*DIMENSIONS, *LEAVE_ONE]
    changes = difference(levels, "E", "D", [*LAG_NUMERIC, *alternatives])
    changes = log_sample("adjacent_complete", changes.assign(**{term: changes[f"delta_{term}"] for term in alternatives}),
                         levels, "两期完整水平样本按相邻财年精确匹配")
    linear(original_changes, "Q1.3", "panel_fd_original_text", "original_text_adjacent", "D_text", fd_controls,
           differenced=True, comparison="panel_fd", stage=BASELINE)
    for term in ["D", *alternatives]:
        stage = (SHARED_D if term == "D" else SHARED_TEXT if term == "D_text"
                 else DIMENSION if term in DIMENSIONS else "leave_one_out")
        spec = "panel_fd" if term == "D" else f"panel_fd_{term}"
        linear(changes, "Q1.3", spec, "adjacent_complete", term, fd_controls,
               differenced=True, comparison="panel_fd", stage=stage)
    for frame, sample_id, term, stage in (
        (original_changes, "original_text_adjacent", "D_text", BASELINE),
        (changes, "adjacent_complete", "D_text", SHARED_TEXT),
        (changes, "adjacent_complete", "D", SHARED_D),
    ):
        for learner in ("lasso", "rf"):
            spec = f"panel_{learner}" if stage == SHARED_D else f"panel_{learner}_{stage}"
            dml(frame, "Q1.3", spec, sample_id, term, learner, dml_controls, True, f"panel_{learner}", stage)

    sector_year = within.lag1_z_industry.astype("string").str[0] + "_" + within.year.astype("string")
    linear(within.assign(sector_year=sector_year), "Q1.3", "panel_industry_year", "repeated_firms",
           controls=LAG_NUMERIC, effects=("stock_code", "sector_year"))
    for qualifier, filtered in (
        ("nonfin", levels.is_financial.eq(False)), ("nonst", levels.is_st.eq(False)),
        ("nonfin_nonst", levels.is_financial.eq(False) & levels.is_st.eq(False)),
    ):
        clean = log_sample(qualifier, repeated(levels.loc[filtered]), levels, f"{qualifier} 重复企业样本")
        linear(clean, "Q1.3", f"panel_{qualifier}", qualifier, controls=LAG_NUMERIC, effects=TWFE)

    limits = config["preprocessing"]["winsor"]["limits"]
    clip = [f"lag1_{field}" for field in config["preprocessing"]["winsor"]["columns"] if field in NUMERIC]
    lower, upper = within[clip].quantile(limits).to_numpy()
    clipped = within.copy()
    clipped[clip] = within[clip].clip(pd.Series(lower, index=clip), pd.Series(upper, index=clip), axis=1)
    linear(clipped, "Q1.3", "panel_clipped_controls", "repeated_firms", controls=LAG_NUMERIC, effects=TWFE)
    diagnose_assets(original_levels, levels, tables, linear, log_sample)

    table = pd.DataFrame(estimates)
    table["q_value"] = np.nan
    families = table.comparison_stage.isin([SHARED_TEXT, DIMENSION, "leave_one_out", "asset_measure"])
    stage = table.comparison_stage.replace({SHARED_TEXT: DIMENSION})
    for _, group in table.loc[families].groupby([table.comparison_id, stage]):
        p = group.p_value.dropna().sort_values()
        adjusted = p * len(p) / np.arange(1, len(p) + 1)
        table.loc[p.index, "q_value"] = adjusted.iloc[::-1].cummin().iloc[::-1].clip(upper=1)
    write_table(table, tables / "q1_estimates.csv")
    write_table(table.loc[table.comparison_id.ne("")], tables / "q1_measure_comparison.csv")
    write_table(diagnostics, tables / "q1_dml_diagnostics.csv")
    write_table(samples, tables / "q1_samples.csv")
    if figures is not None:
        plot_results(table, dose, figures)
    return table


def diagnose_assets(original_levels, levels, tables, linear, log_sample):
    """Use the same financial and balance-sheet observations for all three asset measures."""
    first_pair = log_sample("original_asset_pair", repeated(complete(original_levels, ["asset_pp"])), original_levels,
                            "第一轮文本与数字无形资产占比共同有效的重复企业样本")
    linear(first_pair, "Q1.3", "panel_asset_first_round", "original_asset_pair", "asset_pp", LAG_NUMERIC, TWFE)
    available = levels.q_digital_asset.ne("conflict")
    assets = levels.assign(
        asset_log=np.log1p(levels.x_digital_assets.where(available) / 1_000_000),
        asset_total_pp=100 * levels.x_digital_asset_intensity.where(available & levels.q_financial.ne("conflict")),
        intangible_log=np.log(levels.x_intangible_assets.where(levels.x_intangible_assets.gt(0))),
        industry_section=levels.lag1_z_industry.astype("string").str[0],
    )
    assets["sector_year"] = assets.industry_section + "_" + assets.year.astype("string")
    common = log_sample("asset_balance_common", repeated(complete(assets, [*ASSET_MEASURES, "intangible_log"])),
                        levels, "三种资产度量和控制共同有效，排除质量冲突，保留重复企业")
    threshold = common.x_intangible_assets.quantile(.1)
    large = log_sample("asset_denominator_above_p10", repeated(common.loc[common.x_intangible_assets.gt(threshold)]),
                       common, "排除同口径无形资产分母处于共同样本最低十分位的记录")
    nonfin = log_sample("asset_balance_nonfinancial", repeated(common.loc[common.is_financial.eq(False)]), common,
                        "去掉金融企业后的三种资产度量共同样本")
    mfg = log_sample("asset_balance_manufacturing", repeated(common.loc[common.industry_section.eq("C")]), common,
                     "上期所属行业为制造业的三种资产度量共同样本")
    for frame, sample_id, adjustments, effects in (
        (common, "asset_balance_common", LAG_NUMERIC, TWFE),
        (large, "asset_denominator_above_p10", LAG_NUMERIC, TWFE),
        (nonfin, "asset_balance_nonfinancial", LAG_NUMERIC, TWFE),
        (mfg, "asset_balance_manufacturing", LAG_NUMERIC, TWFE),
        (common, "asset_sector_year", LAG_NUMERIC, ("stock_code", "sector_year")),
        (common, "asset_denominator_control", [*LAG_NUMERIC, "intangible_log"], TWFE),
    ):
        for term in ASSET_MEASURES:
            linear(frame, "Q1.3", f"{sample_id}_{term}", sample_id, term, adjustments, effects,
                   comparison=sample_id, stage="asset_measure")

    coverage = []
    for sector, frame in [("全部", assets), *assets.groupby("industry_section", sort=True)]:
        kept = common.loc[common.industry_section.eq(sector)] if sector != "全部" else common
        if frame.stock_code.nunique() >= 10 and kept.stock_code.nunique() >= 10:
            coverage.append({"industry_section": sector, "n_eligible_obs": len(frame), "n_obs": len(kept),
                             "n_firms": kept.stock_code.nunique(), "coverage": len(kept) / len(frame),
                             "intangible_p10_threshold_yuan": threshold,
                             "small_denominator_share": kept.x_intangible_assets.le(threshold).mean(),
                             "median_intangible_yuan": kept.x_intangible_assets.median()})
    write_table(coverage, tables / "q1_asset_coverage.csv")

    fields = ["x_intangible_assets", "x_digital_assets", "asset_log", "asset_total_pp"]
    pairs = difference(common, "E", "asset_pp", [*LAG_NUMERIC, *fields])
    pairs[["asset_log", "asset_total_pp"]] = pairs[["delta_asset_log", "delta_asset_total_pp"]].to_numpy()
    falling = pairs.delta_x_intangible_assets.lt(0)
    fd_controls = [f"delta_{field}" for field in LAG_NUMERIC]
    change = []
    amount = pairs.x_digital_assets.astype(float)
    previous_amount = pairs.prev_x_digital_assets.astype(float)
    inverse = 1 / pairs.x_intangible_assets.astype(float)
    previous_inverse = 1 / pairs.prev_x_intangible_assets.astype(float)
    pairs["numerator_component_pp"] = 50 * (inverse + previous_inverse) * (amount - previous_amount)
    pairs["denominator_component_pp"] = 50 * (amount + previous_amount) * (inverse - previous_inverse)
    np.testing.assert_allclose(pairs.numerator_component_pp + pairs.denominator_component_pp,
                               pairs.asset_pp, atol=1e-9)
    for name, frame in (("all", pairs), ("denominator_fell", pairs.loc[falling]),
                        ("denominator_stable_or_rose", pairs.loc[~falling])):
        sample_id = f"asset_fd_{name}"
        log_sample(sample_id, frame, pairs, "资产三口径有效的精确相邻财年，按无形资产分母变化分组")
        ratio_rose = frame.asset_pp.gt(0)
        change.append({"sample_id": sample_id, "n_pairs": len(frame), "n_firms": frame.stock_code.nunique(),
                       "n_ratio_rose": int(ratio_rose.sum()), "fraction_ratio_rose": ratio_rose.mean(),
                       "n_ratio_rose_amount_did_not": int((ratio_rose & frame.delta_x_digital_assets.le(0)).sum()),
                       "mean_change_share_pp": frame.asset_pp.mean(),
                       "mean_numerator_component_pp": frame.numerator_component_pp.mean(),
                       "mean_denominator_component_pp": frame.denominator_component_pp.mean()})
        for term in ASSET_MEASURES:
            linear(frame, "Q1.3", f"{sample_id}_{term}", sample_id, term, fd_controls,
                   differenced=True, comparison=sample_id, stage="asset_measure")
    write_table(change, tables / "q1_asset_changes.csv")
