import numpy as np
import pandas as pd

from digitization_ecoml.common import safe_ratio
from digitization_ecoml.composite import COMPOSITE
from digitization_ecoml.features import previous_year
from digitization_ecoml.modeling import build_design, company_folds, preprocessor

from analysis import (CORE_Y, DIGITAL, EDUCATION, MECHANISMS, MIN_VALUE_GROUP, OCCUPATION, SECTORS,
                      TEXT, annual_bins, at_year, composition_decomposition, counts, variation)


def valid_inputs(panel, fields):
    return panel[fields].notna().all(axis=1)


def sample_record(p, question, specification, x, y, base, prior):
    all_valid, complete = p.loc[base], p.loc[base & prior]
    return {"question": question, "specification": specification, "x": x, "y": y,
            "base_n": len(all_valid), "base_firms": all_valid.stock_code.nunique(),
            "complete_n": len(complete), "complete_firms": complete.stock_code.nunique(),
            "complete_firms_repeated": complete.stock_code.value_counts().ge(2).sum(),
            "first_complete_year": complete.year.min(), "last_complete_year": complete.year.max()}


def treatment_variation(frame, field):
    v = variation(frame, field)
    # Alternating removal of the two group means is the additive projection on an unbalanced panel.
    x = frame[field].to_numpy(dtype=float)
    codes = [pd.factorize(frame[key], sort=False)[0] for key in ("stock_code", "year")]
    sizes = [np.bincount(code) for code in codes]
    residual = x - x.mean()
    scale = max(np.ptp(x), 1e-12)
    for _ in range(2_000):
        estimate = residual.copy()
        for code, n in zip(codes, sizes):
            residual -= (np.bincount(code, weights=residual) / n)[code]
        if np.max(np.abs(residual - estimate)) <= 1e-11 * scale:
            break
    else:
        raise RuntimeError(f"双向去均值未收敛 {field}")
    sd = x.std(ddof=1)
    remaining = residual.std(ddof=1)
    return {**v, "total_sd": sd, "two_way_sd": remaining,
            "two_way_variance_fraction": (remaining / sd) ** 2 if sd > 0 else np.nan}


def fixed_effect_support(p, prior, tech, text_dimensions):
    rows = []
    samples = {"field_observed": pd.Series(True, index=p.index)}
    samples.update({y: prior & p[y].notna() for y in ["y_log_employees", *CORE_Y]})
    for y, mask in samples.items():
        fields = [*DIGITAL, *tech, *text_dimensions] if y == "field_observed" else DIGITAL
        for x in fields:
            frame = p.loc[mask & p[x].notna()]
            rows.append({"sample": y, "field": x, **counts(frame), **treatment_variation(frame, x)})
    return pd.DataFrame(rows)


def technical_transitions(p, tech, prior, pre):
    previous = previous_year(p, tech)
    following = at_year(p, p, tech, 1)
    transitions, distribution = [], []
    for field in tech:
        known = previous[field].notna() & p[field].notna()
        for year, g in [("all", p), *p.groupby("year")]:
            zeros, ones = g[field].eq(0).sum(), g[field].eq(1).sum()
            distribution.append({"year": year, "field": field, "zero": zeros, "one": ones,
                                 "missing": len(g) - zeros - ones, "one_rate": ones / (ones + zeros)})
            pairs = g.loc[known.loc[g.index]]
            for start, end in [(0, 0), (0, 1), (1, 0), (1, 1)]:
                risk = previous.loc[pairs.index, field].eq(start)
                matched = pairs.loc[risk & pairs[field].eq(end)]
                follow = following.loc[matched.index, field]
                transitions.append({"year": year, "field": field, "from": start, "to": end, **counts(matched),
                                    "risk_n": risk.sum(), "transition_rate": len(matched) / risk.sum() if risk.any() else np.nan,
                                    "n_with_complete_lag_controls": prior.loc[matched.index].sum(),
                                    "next_year_observed": follow.count(), "next_year_one": follow.eq(1).sum(),
                                    "next_year_one_rate": follow.mean()})
    known_ai = previous.x_ai.notna() & p.x_ai.notna()
    risk_set = known_ai & previous.x_ai.eq(0)
    assert p.loc[known_ai, "x_ai_new_adoption"].eq((risk_set & p.x_ai.eq(1)).loc[known_ai]).all()
    balance = []
    for sample, eligibility in [("risk_set", risk_set), ("complete_lag_controls", risk_set & prior)]:
        for field, value in pre.items():
            zero, one = value.loc[eligibility & p.x_ai.eq(0)].dropna(), value.loc[eligibility & p.x_ai.eq(1)].dropna()
            sd = np.sqrt((zero.var() + one.var()) / 2)
            balance.append({"sample": sample, "field": field, "n_00": len(zero), "n_01": len(one),
                            "mean_00": zero.mean(), "mean_01": one.mean(), "median_00": zero.median(),
                            "median_01": one.median(), "smd_01_minus_00": (one.mean() - zero.mean()) / sd if sd > 0 else np.nan})
    return pd.DataFrame(transitions), pd.DataFrame(distribution), pd.DataFrame(balance), risk_set, known_ai


def moderator_groups(p, history, historical):
    previous = previous_year(p, ["y_bachelor_plus_share", "y_technical_share", "y_production_share"])
    groups = {
        "prior_sector": historical.z_industry.str[0],
        "prior_size": at_year(p, history.assign(group=annual_bins(history.z_size, history.year, 3, "T")), ["group"], -1).group,
        "prior_capital_intensity": at_year(
            p, history.assign(group=annual_bins(history.z_capital_intensity, history.year, 3, "T")), ["group"], -1,
        ).group,
        "prior_bachelor_plus": annual_bins(previous.y_bachelor_plus_share, p.year - 1, 3, "T"),
        "prior_technical": annual_bins(previous.y_technical_share, p.year - 1, 3, "T"),
        "prior_production": annual_bins(previous.y_production_share, p.year - 1, 3, "T"),
    }
    return {key: group.astype("string").fillna("未知") for key, group in groups.items()}


def continuous_support(p, moderators, complete):
    rows = []
    dimensions = {"all": pd.Series("all", index=p.index), "year": p.year, **moderators}
    for dimension, groups in dimensions.items():
        for group, sub in p.groupby(groups):
            for field in [COMPOSITE, TEXT, "x_digital_asset_share", "x_dt_zhao"]:
                valid = sub.loc[sub[field].notna()]
                x = valid[field]
                show = len(valid) >= MIN_VALUE_GROUP
                quantiles = x.quantile([.05, .25, .5, .75, .95]) if show else pd.Series(dtype=float)
                row = {"dimension": dimension, "group": group, "label": SECTORS.get(group, group),
                       "denominator": len(sub), "field": field, **counts(valid), "zero_n": x.eq(0).sum(),
                       "positive_n": x.gt(0).sum(),
                       "half_n": int(np.isclose(x.to_numpy(float), .5, atol=1e-10, rtol=0).sum())
                       if field == "x_digital_asset_share" else np.nan,
                       "complete_lag_controls_n": complete.loc[valid.index].sum()}
                row.update({f"p{q * 100:02.0f}": quantiles.get(q, np.nan) for q in [.05, .25, .5, .75, .95]})
                for outcome in CORE_Y:
                    outcome_valid = valid.loc[valid[outcome].notna() & complete.loc[valid.index]]
                    row[f"complete_n_{outcome}"] = len(outcome_valid)
                    row[f"complete_firms_{outcome}"] = outcome_valid.stock_code.nunique()
                rows.append(row)
    return pd.DataFrame(rows)


def horizon_samples(p, next1, next2, treatment_public, prior):
    rows = []
    h1, h2 = next1.observed.eq(True), next2.observed.eq(True)
    log_initial = np.log(p.y_employees_lag1.astype(float))
    initial = previous_year(p, CORE_Y[1:])
    for outcome in CORE_Y:
        for metric in ["annual_or_level", "cumulative_from_t_minus_1"]:
            if metric == "annual_or_level":
                ys = [p[outcome], next1[outcome].where(h1), next2[outcome].where(h1 & h2)]
            else:
                field = "y_log_employees" if outcome == CORE_Y[0] else outcome
                base = log_initial if outcome == CORE_Y[0] else initial[outcome]
                ys = [p[field] - base, (next1[field] - base).where(h1), (next2[field] - base).where(h1 & h2)]
            anchor = p[COMPOSITE].notna() & p[outcome].notna()
            common = anchor & pd.concat(ys, axis=1).notna().all(axis=1)
            for h, values in enumerate(ys):
                available = anchor & values.notna()
                after_disclosure = treatment_public.le(pd.to_datetime((p.year + h).astype(str) + "-12-31"))
                rows.append({"outcome": outcome, "metric": metric, "h": h,
                             "base_n": available.sum(), "base_firms": p.loc[available, "stock_code"].nunique(),
                             "complete_n": (available & prior).sum(),
                             "complete_firms": p.loc[available & prior, "stock_code"].nunique(),
                             "h0_h1_h2_common_n": common.sum(),
                             "h0_h1_h2_common_complete_n": (common & prior).sum(),
                             "h0_h1_h2_common_complete_firms": p.loc[common & prior, "stock_code"].nunique(),
                             "published_before_outcome_year_end_complete_n": (available & prior & after_disclosure).sum(),
                             "common_and_published_before_outcome_year_end_n": (common & prior & after_disclosure).sum()})
    return pd.DataFrame(rows)


def research_samples(p, tech, text_dimensions, diff, prior, earlier, current, prev, next1, next2,
                     risk_set, moderators):
    records = []

    def record(q, specification, x, y, mask, controls=prior):
        records.append(sample_record(p, q, specification, x, y, mask, controls))

    for x in DIGITAL:
        base = valid_inputs(p, [x, "y_log_employees"])
        record("Q1.1", "employment_level", x, "y_log_employees", base)
        record("Q1.2", "lagged_core", x, "y_log_employees", base)
        record("Q1.2", "contemporaneous_core", x, "y_log_employees", base, current)
        record("Q1.3", "company_year_levels", x, "y_log_employees", base)
        record("Q1.3", "same_year_treatment_and_annual_growth", x, CORE_Y[0], valid_inputs(p, [x, CORE_Y[0]]))
        record("Q1.3", "lagged_treatment_and_annual_growth", f"{x}_lag1", CORE_Y[0],
               prev[x].notna() & p[CORE_Y[0]].notna(), earlier)
        pair = diff[x].notna() & diff.y_log_employees.notna()
        record("Q1.3", "adjacent_first_difference", f"Δ{x}", CORE_Y[0], pair)
    record("Q1.2", "three_source_intersection", "+".join(DIGITAL[:3]), "y_log_employees",
           valid_inputs(p, [*DIGITAL[:3], "y_log_employees"]))
    for question, fields in [("Q2.1", ["y_bachelor_plus", *EDUCATION]), ("Q2.2", OCCUPATION)]:
        for field in fields:
            for y in (field, f"{field}_share"):
                record(question, "level", COMPOSITE, y, valid_inputs(p, [COMPOSITE, y]))
            record("Q2.3", "adjacent_count_and_share", f"Δ{COMPOSITE}", f"Δ{field}+Δ{field}_share",
                   valid_inputs(diff, [COMPOSITE, field, f"{field}_share"]))
    for family in ["education", "occupation"]:
        k = f"closed_{family}"
        quality = f"q_{family}"
        closed = p[k] & prev[k].eq(True) & diff[COMPOSITE].notna()
        y = f"Δy_employees + 闭合{family}"
        record("Q2.4", "closed_adjacent", f"Δ{COMPOSITE}", y, closed)
        record("Q2.4", "neither_year_recovered", f"Δ{COMPOSITE}", y,
               closed & p[quality].ne("recovered") & prev[quality].ne("recovered"))
    for y in ["y_log_employees", *CORE_Y]:
        for x in (COMPOSITE, TEXT, "x_digital_asset_share"):
            record("Q3.1", "continuous", x, y, valid_inputs(p, [x, y]))
    for y in CORE_Y:
        for x in [*tech, *text_dimensions]:
            record("Q3.2", "one_technology_or_dimension", x, y, valid_inputs(p, [x, y]))
        for start, end in [(0, 0), (0, 1)]:
            record("Q3.2", f"ai_risk_{start}{end}", "x_ai_new_adoption", y,
                   risk_set & p.x_ai.eq(end) & p[y].notna())
        anchor = valid_inputs(p, [COMPOSITE, y])
        for modifier, levels in moderators.items():
            record("Q3.3", modifier, COMPOSITE, y, anchor & prev[COMPOSITE].notna() & levels.ne("未知"))
        for h, source in enumerate([p, next1, next2]):
            available = anchor & source[y].notna()
            if h == 2:
                available &= next1.observed.eq(True)
            record("Q3.4", f"Y_t_plus_{h}", COMPOSITE, y, available)
        record("Q3.4", "common_h0_h1_h2", COMPOSITE, y, anchor & next1[y].notna() & next2[y].notna())
        for mechanism in MECHANISMS:
            record("Q3.5", f"same_year_with_{mechanism}", COMPOSITE, y, anchor & p[mechanism].notna())
            record("Q3.5", f"M_t_plus_1_Y_t_plus_2_{mechanism}", COMPOSITE, y,
                   p[COMPOSITE].notna() & next1[mechanism].notna() & next2[y].notna())
    return pd.DataFrame(records)


def coverage_selection(p, prior):
    metrics = {field: p[field].notna() for field in [
        COMPOSITE, TEXT, "x_digital_asset_share", "z_rd_investment_intensity", "z_rd_intensity", "y_bachelor_plus_share",
        "y_postgraduate_share", "y_highschool_below_share", "y_technical_share", "y_production_share",
    ]}
    metrics["complete_lag_controls"] = prior
    rows = []
    dimensions = {"all": pd.Series("all", index=p.index), "year": p.year, "sector": p.sector,
                  "size": p.size_group, "financial": p.is_financial, "st": p.is_st}
    for dimension, group in dimensions.items():
        for value, sub in p.groupby(group):
            for metric, usable in metrics.items():
                valid = sub.loc[usable.loc[sub.index]]
                missing = sub.loc[~usable.loc[sub.index]]
                rows.append({
                    "dimension": dimension, "group": value, "label": SECTORS.get(value, value), "metric": metric,
                    "denominator": len(sub), **counts(valid), "coverage": len(valid) / len(sub),
                    "median_employees_usable": valid.y_employees.median() if len(valid) >= MIN_VALUE_GROUP else np.nan,
                    "median_employees_missing": missing.y_employees.median() if len(missing) >= MIN_VALUE_GROUP else np.nan,
                    "median_size_usable": valid.z_size.median() if valid.z_size.count() >= MIN_VALUE_GROUP else np.nan,
                    "median_size_missing": missing.z_size.median() if missing.z_size.count() >= MIN_VALUE_GROUP else np.nan,
                })
    return pd.DataFrame(rows)


def recovered_sensitivity(p, prior):
    rows = []
    for y, quality in [("y_bachelor_plus_share", "q_education"), ("y_postgraduate_share", "q_education"),
                       ("y_highschool_below_share", "q_education"), ("y_technical_share", "q_occupation"),
                       ("y_production_share", "q_occupation")]:
        initial = p.loc[valid_inputs(p, [TEXT, y])]
        recovered = initial[quality].eq("recovered")
        for name, g in [("all_valid", initial), ("group_recovered", initial.loc[recovered]),
                        ("group_not_recovered", initial.loc[~recovered])]:
            for year, sub in [("all", g), *g.groupby("year")]:
                good = len(sub) >= MIN_VALUE_GROUP
                controlled = sub.loc[prior.loc[sub.index]]
                rows.append({"outcome": y, "quality_group": quality, "sample": name, "year": year,
                             **counts(sub), "complete_n": len(controlled), "complete_firms": controlled.stock_code.nunique(),
                             "mean_outcome": sub[y].mean() if good else np.nan,
                             "mean_text": sub[TEXT].mean() if good else np.nan,
                             "median_employees": sub.y_employees.median() if good else np.nan,
                             "manufacturing_fraction": sub.sector.eq("C").mean() if good else np.nan})
    return pd.DataFrame(rows)


def identities_and_tails(p, tech, text_dimensions):
    checks = {
        "x_tech_breadth = sum(6)": ("x_tech_breadth", p[tech].sum(axis=1, min_count=6)),
        "x_text_intensity = sum(4)": (TEXT, p[text_dimensions].sum(axis=1, min_count=4)),
        "x_digital_asset_share = digital / intangible": (
            "x_digital_asset_share", safe_ratio(p.x_digital_assets, p.x_intangible_assets),
        ),
        "y_bachelor_plus_share = bachelor + postgraduate shares": (
            "y_bachelor_plus_share", p.y_bachelor_share + p.y_postgraduate_share,
        ),
        "y_technical_share = headcount / employees": ("y_technical_share", safe_ratio(p.y_technical, p.y_employees)),
        "y_production_share = headcount / employees": ("y_production_share", safe_ratio(p.y_production, p.y_employees)),
        "z_size = log(total assets)": ("z_size", np.log(p.z_total_assets)),
        "z_leverage = liabilities / total assets": ("z_leverage", safe_ratio(p.z_total_liabilities, p.z_total_assets)),
        "z_labor_cost_per_employee includes current employment": (
            "z_labor_cost_per_employee", safe_ratio(p.z_employee_cash_paid, (p.y_employees + p.y_employees_lag1) / 2),
        ),
        "z_capital_per_employee includes current employment": ("z_capital_per_employee", safe_ratio(p.z_fixed_assets, p.y_employees)),
    }
    identity = []
    for label, (field, formula) in checks.items():
        valid = p[field].notna() & formula.notna()
        identity.append({"relation": label, "field": field, "n": valid.sum(),
                         "equal_within_tolerance": np.isclose(p.loc[valid, field].to_numpy(float),
                                                             formula.loc[valid].to_numpy(float), rtol=1e-10, atol=1e-10).sum()})
    tails = []
    for field in ["y_employees_growth", "y_employees_log_growth", "y_technical_growth", "z_growth", "z_leverage",
                  "z_rd_intensity", "z_rd_investment_intensity", "z_labor_cost_ratio"]:
        s = p[field].dropna()
        tails.append({"field": field, "n": len(s), "median": s.median(), "p99": s.quantile(.99), "p999": s.quantile(.999),
                      "abs_gt_1": s.abs().gt(1).sum(), "abs_gt_10": s.abs().gt(10).sum(), "gt_1": s.gt(1).sum()})
    return pd.DataFrame(identity), pd.DataFrame(tails)


def entry_diagnostics(p, history, config, risk_set):
    rows = []
    cases = [
        ("same_year_ols", "y_employees", "composite", "same_year", "association", "ols"),
        ("same_year_fe", "y_technical_share", "composite", "same_year", "association", "fixed_effects"),
        ("one_year_past_text_forecast", "y_technical_share", "text", "lagged", "prediction", "lasso"),
        ("pre_year_dml_default", "y_bachelor_plus_share", "composite", "same_year", "causal", "dml"),
        ("new_ai_risk", "y_employees_log_growth", "ai_adoption", "change", "causal", "causal_forest"),
    ]
    risk_keys = pd.MultiIndex.from_frame(p.loc[risk_set, ["stock_code", "year"]])
    for case, outcome, measure, relation, purpose, estimator in cases:
        design = build_design(p, history, config, outcome=outcome, measure=measure, relation=relation,
                              purpose=purpose, estimator=estimator)
        y, x = design.outcome.name, design.treatment.name
        outside = (~pd.MultiIndex.from_frame(design.keys).isin(risk_keys)).sum() if case == "new_ai_risk" else np.nan
        entry = {"case": case, "outcome": y, "treatment": x, "default_missing": config["preprocessing"]["profiles"][estimator]["missing"],
                 **counts(design.keys), "n_controls_complete": design.controls.notna().all(axis=1).sum(),
                 "n_outside_formal_panel_risk_set": outside}
        if case == "pre_year_dml_default":
            folds = list(company_folds(design.keys, config))
            for train, held in folds:
                assert not set(design.keys.iloc[train].stock_code) & set(design.keys.iloc[held].stock_code)
            train, held = folds[0]
            transform = preprocessor(design.controls, config, "dml")
            columns = transform.fit(design.controls.iloc[train]).transform(design.controls.iloc[held]).shape[1]
            entry.update(company_folds=len(folds), test_fold_n=len(held), encoded_columns=columns)
        rows.append(entry)
    return pd.DataFrame(rows)


def feasibility(p, history, differences, config, tech, text_dimensions):
    core = config["controls"]["core"]
    historical = at_year(p, history, [*core, "q_financial", "_annual_public"], -1)
    prior = valid_inputs(historical, core) & historical.q_financial.ne("conflict")
    earlier_z = at_year(p, history, [*core, "q_financial"], -2)
    earlier = valid_inputs(earlier_z, core) & earlier_z.q_financial.ne("conflict")
    current = valid_inputs(p, core) & p.q_financial.ne("conflict")
    lag_contract = previous_year(p, [*DIGITAL, "closed_education", "closed_occupation", "q_education", "q_occupation"])
    dated = at_year(p, history, ["_annual_public"], 0)._annual_public
    employment_before = previous_year(p, ["y_employees", *CORE_Y[1:]])
    balance_pre = historical.drop(columns=["z_industry", "z_province", "q_financial", "_annual_public"]).join(
        employment_before.assign(y_log_employees=np.log(employment_before.y_employees))
        .drop(columns="y_employees").add_suffix("_prior"),
    )
    transitions, statuses, balance, risk, known_ai = technical_transitions(p, tech, prior, balance_pre)
    years = [p.year.min(), p.year.max()]
    time = []
    for outcome in CORE_Y:
        for year, g in [("all", p), *p.groupby("year")]:
            x, last = g[COMPOSITE].notna(), lag_contract.loc[g.index, COMPOSITE].notna()
            y = g[outcome].notna()
            dy = differences.loc[g.index, "y_log_employees" if outcome == CORE_Y[0] else outcome].notna()
            dz = prior.loc[g.index]
            time.append({"outcome": outcome, "year": year, "same_year_xy": (x & y).sum(),
                         "same_year_xy_current_z": (x & y & current.loc[g.index]).sum(),
                         "same_year_xy_prior_z": (x & y & dz).sum(), "lagged_x_current_y": (last & y).sum(),
                         "lagged_x_current_y_prior_z_ref_treatment": (last & y & earlier.loc[g.index]).sum(),
                         "adjacent_difference_xy": (last & x & dy).sum(),
                         "adjacent_difference_xy_prior_z": (last & x & dy & dz).sum()})
    y_future = ["observed", "y_log_employees", *CORE_Y, *MECHANISMS]
    next1, next2 = (at_year(p, p, y_future, h) for h in [1, 2])
    moderators = moderator_groups(p, history, historical)
    identities, tails = identities_and_tails(p, tech, text_dimensions)
    timing_tip = pd.DataFrame([{
        "first_year": years[0], "last_year": years[1], "current_z_complete": int(current.sum()),
        "prior_z_complete": int(prior.sum()), "main_composite_n": p[COMPOSITE].count(),
        "main_composite_with_report_date": (p[COMPOSITE].notna() & dated.notna()).sum(),
        "formal_ai_known_pairs": int(known_ai.sum()), "formal_ai_risk_rows": int(risk.sum()),
        "formal_ai_positive_prior_excluded": int((known_ai & ~risk).sum()),
    }])
    tables = {
        "question_samples": research_samples(p, tech, text_dimensions, differences, prior, earlier, current,
                                             lag_contract, next1, next2, risk, moderators),
        "treatment_variation": fixed_effect_support(p, prior, tech, text_dimensions),
        "technology_transitions": transitions, "technology_status": statuses, "ai_baseline_balance": balance,
        "continuous_support": continuous_support(p, moderators, prior),
        "dynamic_alignment": pd.DataFrame(time), "horizon_support": horizon_samples(p, next1, next2, dated, prior),
        "sample_availability": coverage_selection(p, prior),
        "recovery_sensitivity": recovered_sensitivity(p, prior),
        "variable_identities": identities, "distribution_tails": tails, "modeling_entry": entry_diagnostics(p, history, config, risk),
        "analysis_scope": timing_tip, "employment_decomposition": composition_decomposition(p, differences, prior),
    }
    return tables
