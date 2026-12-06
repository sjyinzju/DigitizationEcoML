"""Q1: Employment levels and within-firm employment changes."""

from pathlib import Path

import numpy as np
import pandas as pd

from .common import CORE, NUMERIC, complete, difference, fit_dml, fit_linear


MEASURES = {
    "D": ("x_text_intensity", "次/万字"),
    "breadth": ("x_tech_breadth", "类"),
    "asset_pp": ("x_digital_asset_share", "百分点"),
    "entropy": ("x_dt_zhao", "指数点"),
}
LAG_CORE = [f"lag1_{field}" for field in CORE]
LAG_NUMERIC = [f"lag1_{field}" for field in NUMERIC]


def describe_size(level, tables):
    descriptive = Path(__file__).resolve().parents[2] / "results/descriptive/tables"
    reference = pd.read_csv(descriptive / "digital_groups.csv", dtype={"group": str})
    groups = reference.loc[
        reference.measure.isin(["x_text_intensity", "x_tech_breadth"])
        & reference.outcome.isin(["y_employees", "y_log_employees"])
    ]
    write_table(groups, tables / "q1_groups.csv")

    # Separate the point mass at zero and use pooled deciles for the dose axis.
    positive = level.loc[level.D.gt(0), "D"]
    bins = (1 + pd.qcut(positive, 10, labels=False, duplicates="drop")).reindex(level.index).fillna(0)
    dose = level.groupby(bins.rename("bin"), sort=True).agg(
        n_obs=("D", "size"), n_firms=("stock_code", "nunique"),
        dose_min=("D", "min"), dose_median=("D", "median"), dose_max=("D", "max"),
        mean_log_employment=("E", "mean"), median_employment=("y_employees", "median"),
    ).reset_index()
    write_table(dose, tables / "q1_bins.csv")
    return dose


def write_table(frame, path):
    pd.DataFrame(frame).to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g", lineterminator="\n")


def employment_effect(value, differenced):
    return 100 * (value if differenced else np.expm1(value))


def plot_results(estimates, dose, figures):
    import matplotlib.pyplot as plt

    def save(fig, filename):
        fig.savefig(figures / filename, dpi=180, facecolor="white", bbox_inches="tight")
        plt.close(fig)

    fig, (curve, density) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, height_ratios=[2.5, 1])
    curve.plot(dose.dose_median, dose.mean_log_employment, color="#007F86", marker="o", ms=5)
    curve.set_ylabel("员工人数对数均值")
    curve.set_title("数字化文本强度与就业规模的分箱均值", loc="left")
    density.vlines(dose.dose_median, 0, dose.n_obs, color="#38649A", linewidth=3)
    density.set(xlabel="箱内数字化文本强度中位数（次/万字）", ylabel="企业年数")
    curve.set_xscale("symlog", linthresh=.2)
    density.text(0, -.51, "2015—2023 年 · 零提及单列 · 正值按合并样本十分位分箱", transform=density.transAxes)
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

    fig, ax = plt.subplots(figsize=(8, 4.1), layout="constrained")
    whiskers(ax, [("level_year", "年度效应"), ("level_size", "加入历史资产规模"),
                  ("level_controls", "完整历史控制"), ("level_lasso", "DML · LASSO"),
                  ("level_rf", "DML · 随机森林")],
             "可比企业之间的就业规模差异（95% 置信区间）", "数字化文本强度每万字增加 1 次（就业规模差异，%）")
    save(fig, "q1_2_levels.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    whiskers(axes[0], [("panel_year", "年度效应"), ("panel_controls", "完整历史控制"),
                       ("panel_twfe", "企业与年度固定效应")],
             "共同重复企业样本 · 就业水平", "就业规模差异（%）")
    whiskers(axes[1], [("panel_fd", "线性一阶差分"), ("panel_lasso", "差分 DML · LASSO"),
                       ("panel_rf", "差分 DML · 随机森林")],
             "共同相邻样本 · 就业增长", "就业对数增长差异（×100）")
    fig.suptitle("同一企业内的就业变化与数字化强度每万字增加 1 次（95% 置信区间）")
    save(fig, "q1_3_panel.png")


def run(panel, history, config, tables, figures):
    estimates, diagnostics, samples = [], [], []

    def log_sample(sample_id, frame, before, rule):
        sizes = frame.groupby("stock_code").size()
        samples.append({"sample_id": sample_id, "n_start": len(before), "n_obs": len(frame),
                        "n_firms": len(sizes), "n_singleton": int(sizes.eq(1).sum()),
                        "year_min": frame.year.min(), "year_max": frame.year.max(), "rule": rule})
        return frame

    def record(row, question, spec, sample_id, estimator, controls, effects, learner="", differenced=False):
        term = row["term"]
        field, treatment_unit = MEASURES[term]
        scale = {"asset_pp": 10.0, "entropy": .01}.get(term, 1.0)
        iqr = row["iqr"]
        estimates.append({**row, "question_id": question, "estimate_id": f"{spec}-{term}", "spec_id": spec,
                          "sample_id": sample_id, "estimator": estimator, "learner": learner,
                          "period": "相邻财年差分" if differenced else "同期财年",
                          "treatment": field, "treatment_unit": treatment_unit,
                          "outcome": "y_employees_log_growth" if differenced else "ln(y_employees)",
                          "control_set": " + ".join(controls), "fixed_effects": " + ".join(effects),
                          "contrast_value": scale, "effect_unit": "对数增长×100" if differenced else "%",
                          "effect_value": employment_effect(row["estimate"] * scale, differenced),
                          "effect_ci_low": employment_effect(row["ci_low"] * scale, differenced),
                          "effect_ci_high": employment_effect(row["ci_high"] * scale, differenced),
                          "effect_at_iqr": employment_effect(row["estimate"] * iqr, differenced),
                          "effect_at_iqr_ci_low": employment_effect(row["ci_low"] * iqr, differenced),
                          "effect_at_iqr_ci_high": employment_effect(row["ci_high"] * iqr, differenced)})

    def linear(frame, question, spec, sample_id, d="D", controls=(), effects=("year",), differenced=False):
        estimator = "FD" if differenced else "TWFE" if "stock_code" in effects else "OLS"
        result = fit_linear(frame, "E", d, controls, effects)
        record(result[0], question, spec, sample_id, estimator, controls, effects, differenced=differenced)

    def dml(frame, question, spec, sample_id, learner, controls, differenced=False):
        row, metrics = fit_dml(frame, "E", "D", controls, learner, config)
        record(row, question, spec, sample_id, "FD-DML" if differenced else "DML", controls, ("year",),
               learner, differenced)
        diagnostics.extend({**item, "question_id": question, "spec_id": spec, "sample_id": sample_id}
                           for item in metrics)

    def repeated(frame):
        return frame.loc[frame.stock_code.duplicated(keep=False)].reset_index(drop=True)

    raw = panel.assign(breadth=panel.x_tech_breadth, entropy=panel.x_dt_zhao,
                       asset_pp=100 * panel.x_digital_asset_share.where(panel.q_digital_asset.ne("conflict")))
    for d in MEASURES:
        sample_id = f"observed_{d}"
        observed = log_sample(sample_id, complete(raw, ["E", d]), raw, "就业人数与本项数字化指标有效")
        linear(observed, "Q1.1", f"raw_{d}", sample_id, d, effects=())
        linear(observed, "Q1.1", f"annual_{d}", sample_id, d)
    text = complete(raw, ["E", "D"])
    dose = describe_size(text, tables)
    intersection = log_sample("measure_intersection", complete(text, list(MEASURES)), text, "四项数字化指标均有效")
    for d in MEASURES:
        linear(intersection, "Q1.1", f"intersection_{d}", "measure_intersection", d)

    levels = log_sample("historic_controls", complete(text, LAG_CORE), text, "上一财年十项核心控制完整")
    linear(levels, "Q1.2", "level_year", "historic_controls")
    linear(levels, "Q1.2", "level_size", "historic_controls", controls=["lag1_z_size"])
    linear(levels, "Q1.2", "level_controls", "historic_controls", controls=LAG_CORE)
    for learner in ("lasso", "rf"):
        dml(levels, "Q1.2", f"level_{learner}", "historic_controls", learner, LAG_CORE)

    within = log_sample("repeated_firms", repeated(levels), levels, "至少两条有效企业年度观测")
    linear(within, "Q1.3", "panel_year", "repeated_firms")
    linear(within, "Q1.3", "panel_controls", "repeated_firms", controls=LAG_CORE)
    twfe = ("stock_code", "year")
    linear(within, "Q1.3", "panel_twfe", "repeated_firms", controls=LAG_NUMERIC, effects=twfe)

    controls = [*LAG_NUMERIC, *[f"prev_{field}" for field in LAG_NUMERIC]]
    changes = log_sample("adjacent_complete", difference(levels, "E", "D", LAG_NUMERIC), levels,
                         "两期完整水平样本按相邻财年精确匹配")
    linear(changes, "Q1.3", "panel_fd", "adjacent_complete", controls=[f"delta_{field}" for field in LAG_NUMERIC],
           differenced=True)
    for learner in ("lasso", "rf"):
        dml(changes, "Q1.3", f"panel_{learner}", "adjacent_complete", learner, controls, differenced=True)

    sector_year = within.lag1_z_industry.astype("string").str[0] + "_" + within.year.astype("string")
    linear(within.assign(sector_year=sector_year), "Q1.3", "panel_industry_year", "repeated_firms",
           controls=LAG_NUMERIC, effects=("stock_code", "sector_year"))
    non_fin_st = levels.loc[levels.is_financial.eq(False) & levels.is_st.eq(False)]
    clean = log_sample("nonfin_nonst", repeated(non_fin_st), levels, "排除金融和 ST/PT 记录后保留重复企业")
    linear(clean, "Q1.3", "panel_nonfin_nonst", "nonfin_nonst", controls=LAG_NUMERIC, effects=twfe)
    for d in ("breadth", "asset_pp", "entropy"):
        sample_id = f"panel_{d}_pair"
        pair = log_sample(sample_id, repeated(complete(levels, [d])), levels, f"{MEASURES[d][0]} 与文本共同有效的重复企业")
        for term in ("D", d):
            linear(pair, "Q1.3", f"{sample_id}_{term}", sample_id, term, LAG_NUMERIC, twfe)

    limits = config["preprocessing"]["winsor"]["limits"]
    clip = [f"lag1_{field}" for field in config["preprocessing"]["winsor"]["columns"] if field in NUMERIC]
    lower, upper = within[clip].quantile(limits).to_numpy()
    clipped = within.copy()
    clipped[clip] = within[clip].clip(pd.Series(lower, index=clip), pd.Series(upper, index=clip), axis=1)
    linear(clipped, "Q1.3", "panel_clipped_controls", "repeated_firms", controls=LAG_NUMERIC, effects=twfe)

    table = pd.DataFrame(estimates)
    write_table(table, tables / "q1_estimates.csv")
    write_table(diagnostics, tables / "q1_dml_diagnostics.csv")
    write_table(samples, tables / "q1_samples.csv")
    if figures is not None:
        plot_results(table, dose, figures)
    return table
