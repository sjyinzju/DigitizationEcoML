"""Nonlinear interventional path contrasts for a ten-point change in ΔD."""

from pathlib import Path
import json
import subprocess
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import KEY, _interval, complete, sample_info
from .forest import _score_contrast, rscript
from .q3 import LAG_NUM, adjust_fdr, save_plot
from .q35_discovery import CHANNELS, LABELS, prepare_paths


DOSE_GRID = [(0, 10), (-5, 5), (5, 15), (-10, 0)]
MIN_TEST_FIRMS = 100
BENCHMARK = ("capex_amount", "E", "prior_capital_benchmark")


def select_paths(tables):
    screen = pd.read_csv(tables / "q3_5_round4_screen.csv")
    evidence = pd.read_csv(tables / "q3_5_round4_paths.csv")
    screen = screen.loc[screen.stage.eq("discovery") & screen.group.ne("labor")].copy()
    screen["joint_gain"] = screen[["first_gain_pct", "second_gain_pct"]].min(axis=1)
    evidence = evidence.loc[evidence.stage.eq("discovery") & evidence.window.eq("long")].copy()
    evidence["weaker_stage_p"] = evidence[["first_p", "second_p"]].max(axis=1)
    result = [BENCHMARK]
    for outcomes, role in [(["E", "net_growth"], "discovery_employment"),
                           (["bachelor_share", "technical_share", "production_share"], "discovery_structure")]:
        pairs = screen.loc[screen.outcome.isin(outcomes)]
        if role == "discovery_employment":
            pairs = pairs.loc[pairs.group.ne("capital")]
        ordered = pairs.sort_values(
            ["joint_gain", "second_gain_pct", "outcome", "group"], ascending=[False, False, True, True])
        for group in ordered.itertuples(index=False):
            candidate = evidence.loc[evidence.group.eq(group.group) & evidence.outcome.eq(group.outcome)]
            candidate = candidate.sort_values(["weaker_stage_p", "channel"])
            if len(candidate):
                first = candidate.iloc[0]
                path = (first.channel, first.outcome, role)
                result.append(path)
                break
    rd_counts = screen.loc[screen.group.eq("rd") &
                           screen.outcome.isin(["bachelor_count", "technical_count"])]
    if not rd_counts.empty:
        best = rd_counts.sort_values(["joint_gain", "outcome"], ascending=[False, True]).iloc[0]
        candidate = evidence.loc[evidence.group.eq("rd") & evidence.outcome.eq(best.outcome)]
        if not candidate.empty:
            first = candidate.sort_values(["weaker_stage_p", "channel"]).iloc[0]
            result.append((first.channel, first.outcome, "targeted_rd_counts"))
            if first.channel != "rd_amount":
                result.append(("rd_amount", first.outcome, "targeted_rd_amount_comparison"))
    return result


def make_sample(frame, channel, outcome, with_increment):
    base_y = "pre_E" if outcome in ("E", "net_growth") else f"pre_{outcome}"
    base_m = f"pre_{channel}"
    cumulative = (frame.out_E - frame.pre_E) if outcome == "E" else frame[f"out_{outcome}"]
    if outcome == "net_growth":
        after = cumulative
    else:
        after = frame[f"end_{outcome}"] - frame[f"mid_{outcome}"]
    data = frame.assign(d=frame.delta_D, y=cumulative, y_after=after,
                        m=frame[f"mid_{channel}"] - frame[base_m])
    x = [*LAG_NUM, "pre_D", base_y, base_m]
    sample = complete(data[[*KEY, "held_out", "d", "y", "y_after", "m", "lag1_z_industry", *x]],
                      ["d", "y", "m", *x, *(["y_after"] if with_increment else [])])
    return sample, x


def treatment_support(sample, channel, outcome):
    train = sample.loc[~sample.held_out]
    quantiles = train.pre_D.quantile([1/3, 2/3]).unique()
    bins = [-np.inf, *quantiles, np.inf]
    strata = pd.cut(sample.pre_D, bins, labels=False)
    cells = list(zip(sample.year, strata))
    records, choices = [], []
    for d0, d1 in DOSE_GRID:
        eligible_cells = set()
        for (year, stratum), group in train.groupby([train.year, strata.loc[train.index]]):
            counts = [group.loc[group.d.sub(d).abs().le(2.5), "stock_code"].nunique() for d in [d0, d1]]
            accepted = min(counts) >= 20
            if accepted:
                eligible_cells.add((year, stratum))
            records.append(dict(channel=channel, outcome=outcome, dose_from=d0, dose_to=d1,
                                year=year, prior_D_tertile=stratum + 1, d0_firms=counts[0],
                                d1_firms=counts[1], supported=accepted))
        eligible_rows = np.array([cell in eligible_cells for cell in cells])
        choices.append((int(eligible_rows[~sample.held_out].sum()), (d0, d1), eligible_rows))
    _, doses, rows = max(choices, key=lambda row: row[0])
    for record in records:
        record["selected_dose"] = (record["dose_from"], record["dose_to"]) == doses
    return doses, rows, records


def fit_forests(sample, features, doses, coarse, with_increment):
    payload = sample[["stock_code", "held_out", "d", "m", "y", "y_after"]].copy()
    payload["held_out"] = payload.held_out.astype(int)
    payload["index"] = sample.index
    payload["coarse"] = coarse.astype(int)
    x = sample[features].copy()
    sector = sample.lag1_z_industry.astype("string").str[0].fillna("unknown")
    for name, values in [("year", sample.year), ("sector", sector)]:
        x[name] = pd.Categorical(values, categories=values.loc[~sample.held_out].unique())
    x = pd.get_dummies(x, columns=["year", "sector"], dtype=float)
    x.columns = [f"x_{i}" for i in range(len(x.columns))]
    payload = pd.concat([payload, x], axis=1)
    script = Path(__file__).with_suffix(".R").read_text(encoding="utf-8")
    with TemporaryDirectory(prefix="digitization-mediation-") as temporary:
        folder = Path(temporary)
        payload.to_csv(folder / "input.csv", index=False)
        subprocess.run([rscript(), "--vanilla", "-", "input.csv", "predictions.csv",
                        *map(str, doses), str(int(with_increment))], input=script,
                       cwd=folder, text=True, check=True)
        return pd.read_csv(folder / "predictions.csv").set_index("index")


def mean_interval(values, firms):
    point = values.mean()
    influence = ((values - point) / len(values)).groupby(firms).sum()
    g = len(influence)
    se = np.linalg.norm(influence) * np.sqrt(g / (g - 1))
    low, high, p = _interval(point, se, g)
    return point, low, high, p


def panel_frame(panel, history):
    frame = prepare_paths(panel, history)
    return frame.merge(panel[KEY + ["lag1_z_industry"]], on=KEY, how="left", validate="one_to_one")


def summarize_path(frame, channel, outcome, role, with_increment):
    if role.startswith("targeted_rd_"):
        frame = frame.dropna(subset=["pre_rd_amount", "mid_rd_amount",
                                    "pre_z_rd_investment_intensity", "mid_z_rd_investment_intensity"])
    sample, x = make_sample(frame, channel, outcome, with_increment)
    train = sample.loc[~sample.held_out]
    hold = sample.loc[sample.held_out]
    doses, coarse, records = treatment_support(sample, channel, outcome)
    outcome_unit = "百分点" if outcome.endswith("_share") else (
        "ln(1+人数)差×100" if outcome.endswith("_count") else "ln(人数)差×100")
    meta = dict(channel=channel, channel_label=CHANNELS[channel][0],
                mediator_unit=CHANNELS[channel][1], outcome=outcome, outcome_label=LABELS[outcome],
                outcome_unit=outcome_unit,
                treatment="delta_D_t", dose_from=doses[0], dose_to=doses[1], role=role,
                n_train=len(train), firms_train=train.stock_code.nunique(),
                n_holdout=len(hold), firms_holdout=hold.stock_code.nunique(),
                n_coarse_support=int(coarse[sample.held_out].sum()),
                firms_coarse_support=sample.loc[coarse & sample.held_out, "stock_code"].nunique(),
                inference="95% firm-clustered interval conditional on trained forests")
    print(f"Nonlinear mechanism: {channel} → {outcome}, ΔD {doses[0]} → {doses[1]}", flush=True)
    if meta["firms_coarse_support"] < MIN_TEST_FIRMS:
        return [dict(meta, status="insufficient_coarse_dose_support")], records, None
    pred = fit_forests(sample, x, doses, coarse, with_increment)
    hold = hold.join(pred)
    supported = hold.dropna(subset=["y00"])
    if outcome == "net_growth":
        main = "Y(t+2)−Y(t+1)"
    else:
        main = "Y(t+2)−Y(t−1)"
    meta.update(sample_info(supported),
                channel_window="M(t+1)−M(t−1)",
                n_conditional_dose_support=int((coarse[sample.held_out] &
                    hold[["support_d0", "support_d1"]].ge(.025).all(axis=1)).sum()),
                mean_dose0_mass=hold.support_d0.mean(), mean_dose1_mass=hold.support_d1.mean(),
                mean_overlap0=supported.support_m0.mean(), mean_overlap1=supported.support_m1.mean())
    for metric in ["y", "m"]:
        observed = hold[metric]
        predicted = hold[f"observed_{metric}_prediction"]
        meta[f"r2_holdout_primary_{metric}"] = 1 - (observed - predicted).pow(2).mean() / observed.var(ddof=0)
    if meta["n_firms"] < MIN_TEST_FIRMS:
        return [dict(meta, status="insufficient_conditional_support")], records, None
    rows = []
    contrasts = [(main, "central_overlap", ""), (main, "untrimmed_same_rows", "all_")]
    if with_increment:
        contrasts.append(("Y(t+2)−Y(t+1)", "central_overlap", "after_"))
    for window, distribution, prefix in contrasts:
        y00, y10, y11 = [supported[f"{prefix}{name}"] for name in ("y00", "y10", "y11")]
        central = distribution == "central_overlap"
        row = dict(meta, status="estimated", outcome_window=window, distribution=distribution,
                   y00_mean=100 * y00.mean(), y10_mean=100 * y10.mean(), y11_mean=100 * y11.mean(),
                   m0_mean=100 * supported.m0.mean() if central else np.nan,
                   m1_mean=100 * supported.m1.mean() if central else np.nan)
        for label, values in [("total", y11-y00), ("direct", y10-y00), ("indirect", y11-y10),
                              ("mediator", supported.m1-supported.m0)]:
            if label == "mediator" and not central:
                continue
            stats = mean_interval(100 * values, supported.stock_code)
            row.update({f"{label}_{name}": v for name, v in zip(["estimate", "ci_low", "ci_high", "p"], stats)})
        rows.append(row)
    return rows, records, supported


def conditional_path(panel, supported, tables):
    if supported is None:
        return [{"status": "capital_path_unavailable"}]
    path = tables / "q3_3_profile_rules.csv"
    if not path.exists():
        return [{"status": "q33_rule_artifact_unavailable"}]
    from .q33_profiles import prepare_profiles, rule_mask

    rules = pd.read_csv(path)
    rules = rules.loc[rules.outcome.eq("y_employees_log_growth") & rules.component.eq("difference") &
                      rules.method.eq("orthogonal_score")].dropna(subset=["high_rule", "low_rule"])
    if rules.empty:
        return [{"status": "q33_rule_unavailable"}]
    rule = rules.iloc[0]
    profile = prepare_profiles(panel).set_index(KEY)
    rows, groups = [], []
    for group in ("low", "high"):
        definition = json.loads(rule[f"{group}_rule"])
        keys = profile.index[rule_mask(profile, definition)]
        data = supported.loc[pd.MultiIndex.from_frame(supported[KEY]).isin(keys)]
        row = dict(group=group, rule=rule[f"{group}_rule"], channel="capex_amount", outcome="E",
                   inference="exploratory, Q3.3 and Q3.5 historical firm partitions differ", **sample_info(data))
        if row["n_firms"] < MIN_TEST_FIRMS:
            rows.append(dict(row, status="insufficient_rule_support"))
            continue
        for label, values in [("total", data.y11-data.y00), ("indirect", data.y11-data.y10)]:
            stats = mean_interval(100 * values, data.stock_code)
            row.update({f"{label}_{name}": v for name, v in zip(["estimate", "ci_low", "ci_high", "p"], stats)})
        rows.append(dict(row, status="estimated"))
        groups.append(data.assign(group=group))
    if len(groups) == 2:
        pair = pd.concat(groups, ignore_index=True)
        contrast = dict(group="high-minus-low", rule="high minus low", channel="capex_amount", outcome="E",
                        inference=rows[0]["inference"], status="estimated", **sample_info(pair))
        for name, contribution in [("total", pair.y11-pair.y00), ("indirect", pair.y11-pair.y10)]:
            *_, row = _score_contrast(pair.assign(score=100 * contribution), "low", "high")
            contrast.update({f"{name}_{field}": row[field] for field in ["estimate", "ci_low", "ci_high"]})
            contrast[f"{name}_p"] = row["p_value"]
        rows.append(contrast)
    return rows


def draw_paths(result, figures):
    main = result.loc[result.status.eq("estimated")].copy()
    if main.empty:
        return
    main = main.loc[main.distribution.eq("central_overlap")]
    main = main.drop_duplicates(["channel", "outcome"])
    plt.rcParams.update({"axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(9.6, 1.5 * len(main) + 2.5))
    yr = np.arange(len(main))
    for offset, quantity, label, color in [(-.18, "total", "总体", "#123a55"),
                                            (0, "direct", "固定渠道分布", "#6194af"),
                                            (.18, "indirect", "经渠道分布变化", "#a84a36")]:
        estimate = main[f"{quantity}_estimate"]
        ax.errorbar(estimate, yr+offset, xerr=[estimate-main[f"{quantity}_ci_low"],
                                             main[f"{quantity}_ci_high"]-estimate],
                    marker="o", color=color, linestyle="none", capsize=3, label=label)
    names = [f"{r.channel_label} → {r.outcome_label}\nΔD {r.dose_from} → {r.dose_to} · {r.n_firms:,} 家"
             for r in main.itertuples(index=False)]
    ax.set_yticks(yr, names)
    ax.invert_yaxis()
    ax.axvline(0, color="#b6bec5", lw=1)
    ax.set(title="非线性渠道模型的就业变化\n渠道取从 t−1 到 t+1 年的变化",
           xlabel="就业规模为对数变化×100，占比为百分点")
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    save_plot(fig, figures / "q3_5_round4_nonlinear_paths")


def run(panel, history, tables, figures):
    frame = panel_frame(panel, history)
    results, diagnostics = [], []
    capital = None
    for channel, outcome, role in select_paths(tables):
        rows, overlap, supported = summarize_path(frame, channel, outcome, role, role == "discovery_structure")
        results.extend(rows)
        diagnostics.extend(overlap)
        if role == "prior_capital_benchmark":
            capital = supported
    result = pd.DataFrame(results)
    if result.status.eq("estimated").any():
        main = result.loc[result.status.eq("estimated") & result.distribution.eq("central_overlap") &
                          ~result.role.str.startswith("targeted_rd_")]
        main = main.drop_duplicates(["channel", "outcome"])
        result.loc[main.index, "indirect_q"] = adjust_fdr(
            main.rename(columns={"indirect_p": "p_value"}), ["distribution"]).q_value
    result.to_csv(tables / "q3_5_round4_nonlinear_paths.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(tables / "q3_5_round4_nonlinear_support.csv", index=False)
    pd.DataFrame(conditional_path(panel, capital, tables)).to_csv(
        tables / "q3_5_round4_nonlinear_conditional.csv", index=False)
    draw_paths(result, figures)
