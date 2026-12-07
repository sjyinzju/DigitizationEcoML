"""Q3.4. Outcome levels and annual or cumulative changes across fiscal horizons."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from digitization_ecoml.composite import CHANGE
from .common import KEY, align, complete, fit_linear
from .q3 import (LABELS, LAG_CORE, LAG_NUM, ORANGE, OUTCOMES, TEAL, TWFE, adjust_fdr,
                 clean_outcomes, result_rows, save_plot)


HORIZONS = range(6)
MEASURES = {"level": "期末水平", "cumulative_change": "累计变化", "annual_change": "单年变化"}
SAMPLES = {"common_h0_h3": ("当年至三年后共同样本", TEAL, "-", "o", -.09),
           "horizon_available": ("各期限最大样本", ORANGE, "--", "s", 0),
           "common_h0_h5": ("当年至五年后共同样本", "#526B83", ":", "^", .09)}
LAG2_CORE = [f"lag2_{name.removeprefix('lag1_')}" for name in LAG_CORE]
LAG2_NUM = [f"lag2_{name.removeprefix('lag1_')}" for name in LAG_NUM]


def aligned_outcomes(panel):
    frame = panel[[*KEY, "D", CHANGE, *LAG_CORE, *LAG2_CORE, *OUTCOMES]].copy()
    for h in [-2, -1, *HORIZONS[1:]]:
        frame = align(frame, OUTCOMES, -h, f"h{h}_")
    return frame.rename(columns={y: f"h0_{y}" for y in OUTCOMES})


def display_units(results):
    results["x_step"] = 10
    results["x_unit"] = np.where(results.term.eq("D"), "D points", "adjacent-year change in D points")
    log_level = results.spec_id.eq("level") & ("horizon" in results)
    results["y_unit"] = np.select(
        [results.outcome.ne("E"), log_level], ["percentage points", "natural log x 100"],
        default="natural log difference x 100",
    )
    for column in ("estimate", "ci_low", "ci_high"):
        results[f"{column}_display"] = results[column] * 100 * results.x_step
    return results


def estimate_panel(frame):
    estimates, contrasts = [], []
    for outcome in OUTCOMES:
        level = {h: f"h{h}_{outcome}" for h in [-2, -1, *HORIZONS]}
        cumulative = {h: f"cumulative_h{h}" for h in HORIZONS}
        annual = {h: f"annual_h{h}" for h in [-1, *HORIZONS]}
        changes = {cumulative[h]: frame[level[h]] - frame[level[-1]] for h in HORIZONS}
        changes.update({annual[h]: frame[level[h]] - frame[level[h - 1]] for h in [-1, *HORIZONS]})
        data = frame.assign(**changes)

        for treatment, measures in [("D", {"level": level}),
                                    (CHANGE, {"cumulative_change": cumulative, "annual_change": annual})]:
            controls = [treatment, *LAG_CORE]
            lag_pair = [level[-1]] if treatment == CHANGE else []
            common = {}
            for last in (3, 5):
                path = [level[h] for h in range(last + 1)]
                common[f"common_h0_h{last}"] = complete(data, [*controls, *lag_pair, *path])
            for h in HORIZONS:
                path = [level[k] for k in range(-1, h + 1)] if treatment == CHANGE else [level[h]]
                available = complete(data, [*controls, *path])
                samples = {"horizon_available": available, **common}
                for sample, subset in samples.items():
                    if sample == "common_h0_h3" and h > 3:
                        continue
                    for measure, targets in measures.items():
                        if measure == "annual_change" and h == 0:
                            continue  # This is exactly the cumulative h=0 row.
                        fitted = fit_linear(subset, targets[h], treatment, LAG_NUM, TWFE)
                        estimates.extend(result_rows(fitted, "Q3.4", measure, outcome, sample=sample, horizon=h,
                                                     multiplicity_family=measure))
            for sample, pairs in [("common_h0_h3", [(0, h) for h in HORIZONS[1:4]]),
                                  ("common_h0_h5", [(3, 5)])]:
                subset = common[sample]
                for earlier, later in pairs:
                    for measure, targets in measures.items():
                        paired = subset.assign(horizon_difference=subset[targets[later]] - subset[targets[earlier]])
                        fitted = fit_linear(paired, "horizon_difference", treatment, LAG_NUM, TWFE)
                        contrasts.extend(result_rows(fitted, "Q3.4", measure, outcome, sample=sample,
                                                      horizon_earlier=earlier, horizon_later=later,
                                                      multiplicity_family=f"{measure}_horizon_contrast"))
            if treatment == CHANGE:
                for h in HORIZONS[:4]:
                    fitted = fit_linear(common["common_h0_h3"], cumulative[h], CHANGE,
                                        [*LAG_NUM, level[-1]], TWFE)
                    estimates.extend(result_rows(fitted, "Q3.4", "cumulative_change_lagged_outcome", outcome,
                                                 sample="common_h0_h3", horizon=h,
                                                 multiplicity_family="lagged_outcome_sensitivity"))

        before = complete(data, [CHANGE, *LAG2_CORE, annual[-1], annual[0]])
        for h in (-1, 0):
            measure = "pretrend" if h < 0 else "contemporaneous_same_pretrend_sample"
            fitted = fit_linear(before, annual[h], CHANGE, LAG2_NUM, TWFE)
            estimates.extend(result_rows(fitted, "Q3.4", measure, outcome, sample="common_pretrend_and_h0",
                                         horizon=h, multiplicity_family=measure))

    def table(rows):
        return display_units(adjust_fdr(pd.DataFrame(rows), ["sample", "multiplicity_family"]))

    return table(estimates), table(contrasts)


def coverage_tables(panel, estimates, tables):
    rows = []
    for year, block in panel.groupby("year", sort=True):
        rows.append({"year": year, "n_panel": len(block), "n_firms": block.stock_code.nunique(),
                     "n_D": block.D.notna().sum(), "n_delta_D": block[CHANGE].notna().sum(),
                     "n_delta_D_at_least_10": block[CHANGE].ge(10).sum()})
    pd.DataFrame(rows).to_csv(tables / "q3_4_panel_coverage.csv", index=False)

    cover = estimates.copy()
    cover["first_D_fy"] = cover.year_min - cover.term.eq(CHANGE).astype(int)
    cover["last_D_fy"] = cover.year_max
    annual = cover.spec_id.isin(["annual_change", "pretrend", "contemporaneous_same_pretrend_sample"])
    cover["first_Y_fy"] = cover.year_min + np.select(
        [cover.spec_id.eq("level"), annual], [cover.horizon, cover.horizon - 1], default=-1,
    )
    cover["last_Y_fy"] = cover.year_max + cover.horizon
    cover["first_Y_endpoint_fy"] = cover.year_min + cover.horizon
    cover["controls_fy_offset"] = np.where(cover["sample"].eq("common_pretrend_and_h0"), -2, -1)
    cover["n_obs_removed_by_fixed_effects"] = cover.n_obs_input - cover.n_obs
    cover[["term", "spec_id", "outcome", "sample", "horizon", "year_min", "year_max", "first_D_fy", "last_D_fy",
           "first_Y_fy", "first_Y_endpoint_fy", "last_Y_fy", "controls_fy_offset", "n_obs_input", "n_firms_input",
           "n_obs", "n_firms", "n_obs_removed_by_fixed_effects", "sample_hash", "within_sd", "status"]].to_csv(
               tables / "q3_4_dynamic_coverage.csv", index=False,
           )


def plot_horizons(estimates, measures, figures):
    fig, axes = plt.subplots(4, len(measures), figsize=(5.9 * len(measures), 9.4),
                             squeeze=False, sharex=True, layout="constrained")
    for j, measure in enumerate(measures):
        subset = estimates[estimates.spec_id.eq(measure)]
        if measure == "annual_change":
            subset = pd.concat([estimates.query("spec_id == 'cumulative_change' and horizon == 0"), subset])
        for ax, outcome in zip(axes[:, j], OUTCOMES):
            for sample, (label, color, line, marker, offset) in SAMPLES.items():
                d = subset.query("sample == @sample and outcome == @outcome").sort_values("horizon")
                ax.errorbar(d.horizon + offset, d.estimate_display,
                            yerr=np.vstack([d.estimate_display - d.ci_low_display,
                                            d.ci_high_display - d.estimate_display]),
                            label=label, color=color, linestyle=line, marker=marker, capsize=2)
            ax.axhline(0, color="#536570", linewidth=.8)
            ax.grid(axis="y", alpha=.25)
            ax.set_title(LABELS[outcome], loc="left", fontsize=10)
            ax.set_ylabel("对数×100" if outcome == "E" else "百分点")
        axes[-1, j].set_xticks(list(HORIZONS))
        axes[-1, j].set_xlabel(f"{MEASURES[measure]}对应期限 h（年）")
    axes[0, 0].legend(loc="best", fontsize=7, frameon=False)
    levels = measures == ["level"]
    fig.suptitle("数字化水平与未来就业水平" if levels else "数字化年度变化与后续就业调整")
    treatment = "D" if levels else "相邻财年 ΔD"
    fig.supxlabel(f"{treatment} +10 点 · 企业和起点年固定效应 · 企业聚类 95% 区间", fontsize=9)
    save_plot(fig, figures / ("q3_4_dynamic_levels" if levels else "q3_4_dynamic_changes"))


def run(panel, tables, figures):
    frame = aligned_outcomes(clean_outcomes(panel))
    estimates, contrasts = estimate_panel(frame)
    estimates.to_csv(tables / "q3_4_dynamic_estimates.csv", index=False)
    contrasts.to_csv(tables / "q3_4_dynamic_contrasts.csv", index=False)
    coverage_tables(panel, estimates, tables)
    plot_horizons(estimates, ["level"], figures)
    plot_horizons(estimates, ["cumulative_change", "annual_change"], figures)
