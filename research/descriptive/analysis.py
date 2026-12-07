import numpy as np
import pandas as pd

from digitization_ecoml.common import KEY, safe_ratio
from digitization_ecoml.composite import COMPOSITE
from digitization_ecoml.features import previous_year


DIGITAL = ["x_text_intensity", "x_tech_breadth", "x_digital_asset_share", "x_dt_zhao", COMPOSITE]
TEXT = DIGITAL[0]
TEXT_DIRECTIONS = ["x_dta", "x_ibm", "x_im", "x_mis"]
CORE_Y = ["y_employees_log_growth", "y_bachelor_plus_share", "y_technical_share", "y_production_share"]
EDUCATION = ["y_postgraduate", "y_bachelor", "y_college", "y_highschool_below", "y_edu_other"]
OCCUPATION = ["y_technical", "y_production", "y_finance", "y_sales", "y_job_other"]
STRUCTURES = {"education": EDUCATION, "occupation": OCCUPATION}
MECHANISMS = ["z_rd_investment_intensity", "z_capex_ratio", "z_growth", "z_labor_cost_ratio", "z_rd_intensity"]
SECTORS = dict(zip("ABCDEFGHIJKLMNOPQRS", [
    "农林牧渔", "采矿", "制造", "公用事业", "建筑", "批发零售", "交通运输", "住宿餐饮",
    "信息与软件服务", "金融", "房地产", "租赁及商务服务", "科研技术服务", "水利环境及公共设施",
    "居民服务", "教育", "卫生及社会工作", "文化体育娱乐", "综合",
]))
PROVINCES = dict(zip(
    "11 12 13 14 15 21 22 23 31 32 33 34 35 36 37 41 42 43 44 45 46 50 51 52 53 54 61 62 63 64 65 71 81 82".split(),
    "北京 天津 河北 山西 内蒙古 辽宁 吉林 黑龙江 上海 江苏 浙江 安徽 福建 江西 山东 河南 湖北 湖南 广东 广西 海南 重庆 四川 贵州 云南 西藏 陕西 甘肃 青海 宁夏 新疆 台湾 香港 澳门".split(),
))
MIN_VALUE_GROUP = 20


def counts(frame):
    return {"n": len(frame), "firms": frame.stock_code.nunique()}


def at_year(target, source, fields, offset):
    keys = pd.MultiIndex.from_arrays([target.stock_code, target.year.astype(int) + offset], names=KEY)
    return source.set_index(KEY)[fields].reindex(keys).set_axis(target.index)


def annual_bins(values, year, groups, prefix="Q"):
    # Midranks preserve ties. Some group numbers may be absent.
    rank = values.groupby(year).rank(method="average", pct=True)
    return pd.cut(rank, np.linspace(0, 1, groups + 1),
                  labels=[f"{prefix}{i + 1}" for i in range(groups)]).astype("string")


def prepare(panel):
    p = panel.copy()
    p["y_log_employees"] = np.log(p.y_employees)
    p["y_bachelor_plus"] = p[["y_bachelor", "y_postgraduate"]].sum(axis=1, min_count=2)
    p["sector"] = p.z_industry.str[0].fillna("未知")
    p["size_group"] = annual_bins(p.z_size, p.year, 5).fillna("未知")
    p["capital_group"] = annual_bins(p.z_capital_intensity, p.year, 3, "T").fillna("未知")
    p["observed"] = True
    for family, fields in STRUCTURES.items():
        p[f"closed_{family}"] = p[fields].sum(axis=1, min_count=len(fields)).eq(p.y_employees).fillna(False)
    return p


def sample_tables(p):
    by_company = p.groupby("stock_code", sort=False)
    company = by_company.agg(years=("year", "size"), first=("year", "min"), last=("year", "max"),
                             listed=("list_date", "first"), delisted=("delist_date", "first"))
    company["gaps"] = company["last"] - company["first"] + 1 - company.years
    starting_years = pd.to_datetime(company.listed).dt.year
    ending_years = pd.to_datetime(company.delisted).dt.year
    list_year = pd.to_datetime(p.list_date).dt.year
    previous_n = previous_year(p, ["y_employees"]).y_employees
    year_rows = []
    for year, current in p.groupby("year"):
        current_set = set(current.stock_code)
        prior = p.loc[p.year.eq(year - 1)]
        prior_set = set(prior.stock_code)
        has_previous = year > p.year.min()
        with_prev = previous_n.loc[current.index].notna()
        enters = current.loc[~with_prev]
        leaves = prior.loc[~prior.stock_code.isin(current_set)]
        reentry = enters.stock_code.map(company["first"]).lt(year)
        last_observed = leaves.stock_code.map(company["last"]).eq(year - 1)
        new_listed = list_year.loc[current.index].eq(year)
        year_rows.append({
            "year": year, **counts(current), "financial": current.is_financial.sum(), "st": current.is_st.sum(),
            "listed_in_year_and_observed": int(new_listed.sum()),
            "listed_in_year_among_all_panel_firms": int(starting_years.eq(year).sum()),
            "delisted_in_year_among_all_panel_firms": int(ending_years.eq(year).sum()),
            "first_observed": int(company["first"].eq(year).sum()),
            "common_with_prior": len(current_set & prior_set) if has_previous else None,
            "enter": len(enters) if has_previous else None, "reentry": reentry.sum() if has_previous else None,
            "enter_first_observation_already_listed": (~reentry & ~new_listed.loc[enters.index]).sum() if has_previous else None,
            "exit": len(leaves) if has_previous else None,
            "exit_last_observation": last_observed.sum() if has_previous else None,
            "exit_delisted_by_year_end": leaves.stock_code.map(ending_years).le(year).sum() if has_previous else None,
        })
    distribution = []
    dimension_values = {
        "sector": (p.sector, SECTORS),
        "province": (p.z_province.str[:2].fillna("未知"), PROVINCES),
        "annual_size_quintile": (p.size_group, {}),
    }
    for dimension, (groups, labels) in dimension_values.items():
        for year, subset in [("all", p), *p.groupby("year")]:
            for group, g in subset.groupby(groups):
                distribution.append({"year": year, "dimension": dimension, "group": group,
                                     "label": labels.get(group, group), **counts(g), "row_share": len(g) / len(subset),
                                     "median_assets_yuan": g.z_total_assets.median() if g.z_total_assets.count() >= MIN_VALUE_GROUP else np.nan})
    continuity = company.groupby("years").agg(firms=("gaps", "size"), interrupted=("gaps", lambda x: x.gt(0).sum()),
                                              missing_inside_span=("gaps", "sum")).reset_index()
    continuity["firm_years"] = continuity.years * continuity.firms
    continuity["firm_share"] = continuity.firms / len(company)
    return {"annual_sample": pd.DataFrame(year_rows), "sample_composition": pd.DataFrame(distribution),
            "panel_continuity": continuity}


def variation(frame, field):
    y = frame[field].astype(float)
    group = y.groupby(frame.stock_code, sort=False)
    means = group.mean().dropna()
    y_within = y - group.transform("mean")
    spreads = group.max() - group.min()
    return {"within_sd": y_within.std(), "between_sd_firm_means": means.std(),
            "firms_with_change": int(spreads.gt(1e-12).sum()), "firms_repeated": int(group.count().ge(2).sum())}


def variable_info(field, dictionary):
    derived = {
        COMPOSITE: ("X", "三维等权数字化指数", "指数点"),
        "y_log_employees": ("Y", "员工总人数自然对数", "对数人"),
        "y_bachelor_plus": ("Y", "本科及以上员工人数", "人"),
    }
    group, label, unit = derived[field] if field in derived else dictionary.loc[field, ["group", "meaning", "unit"]]
    if field in [TEXT, *TEXT_DIRECTIONS]:
        return group, label, "次/万字", 10_000
    if unit in {"比例", "财务比率", "增长率"}:
        return group, label, "%", 100
    return group, label, unit, 1


def describe(p, dictionary, tech, core):
    variables = dict.fromkeys([
        *DIGITAL, *tech, *TEXT_DIRECTIONS, "y_employees", "y_log_employees", "y_employees_growth",
        *CORE_Y, "y_technical_growth", "y_technical_log_change", "y_bachelor_plus",
        *EDUCATION, *OCCUPATION, *[f"{field}_share" for field in EDUCATION + OCCUPATION],
        *[field for field in core if field not in {"z_industry", "z_province"}],
        "z_total_assets", "z_operating_revenue", "z_rd_investment", "z_rd_expense",
        "z_capex", "z_employee_cash_paid", *MECHANISMS,
    ])
    rows = []
    for field in variables:
        group, label, unit, scale = variable_info(field, dictionary)
        values = p[field].astype(float) * scale
        q = values.quantile([.01, .05, .25, .5, .75, .95, .99])
        v = variation(p, field)
        rows.append({"field": field, "group": group, "label": label, "unit": unit,
                     "n": values.count(), "firms": p.loc[values.notna(), "stock_code"].nunique(),
                     "missing_rate": values.isna().mean(), "n_zero": values.eq(0).sum(),
                     "mean": values.mean(), "sd": values.std(), "min": values.min(), "max": values.max(),
                     **{f"p{100 * quantile:02.0f}": value for quantile, value in q.items()},
                     **v, "within_sd": v["within_sd"] * scale, "between_sd_firm_means": v["between_sd_firm_means"] * scale})
    return pd.DataFrame(rows)


def trend_samples(p, fields):
    valid = p.dropna(subset=fields)
    fixed = valid.groupby("stock_code").year.transform("size").eq(p.year.nunique())
    return (("all", valid), ("fixed", valid.loc[fixed]))


def annual_trends(p, tech):
    values, work, structures, closure, samples = [], [], [], [], []
    for field in [*DIGITAL, *tech, *TEXT_DIRECTIONS]:
        for cohort, frame in trend_samples(p, [field]):
            for year, g in frame.groupby("year"):
                values.append({"year": year, "cohort": cohort, "field": field, **counts(g),
                               "mean": g[field].mean(), "median": g[field].median(), "n_zero": g[field].eq(0).sum()})
    for cohort, frame in trend_samples(p, ["y_employees"]):
        for year, g in frame.groupby("year"):
            work.append({"year": year, "cohort": cohort, **counts(g), "total": g.y_employees.sum(),
                         "mean": g.y_employees.mean(), "median": g.y_employees.median(),
                         "growth_n": g.y_employees_growth.count(), "mean_growth": g.y_employees_growth.mean(),
                         "mean_log_growth": g.y_employees_log_growth.mean(),
                         "median_log_growth": g.y_employees_log_growth.median()})
    prev = previous_year(p, ["y_employees"]).y_employees
    for year, current in p.loc[p.year.gt(p.year.min())].groupby("year"):
        prior = p.loc[p.year.eq(year - 1)]
        row_previous = prev.loc[current.index]
        common = current.loc[row_previous.notna()]
        begin = row_previous.loc[common.index]
        end = common.y_employees
        entrants = int(current.y_employees.sum() - end.sum())
        exits = int(prior.y_employees.sum() - begin.sum())
        delta = int((end - begin).sum())
        net = int(current.y_employees.sum() - prior.y_employees.sum())
        assert net == delta + entrants - exits
        samples.append({"year": year, **counts(common), "common_prior_total": begin.sum(),
                        "common_current_total": end.sum(), "common_delta": delta,
                        "common_total_growth": end.sum() / begin.sum() - 1,
                        "common_mean_log_growth": (np.log(end) - np.log(begin)).mean(),
                        "common_median_log_growth": (np.log(end) - np.log(begin)).median(),
                        "added_firm_employees": entrants, "removed_firm_employees": exits, "full_sample_delta": net})
    for family, categories in STRUCTURES.items():
        for field in categories + (["y_bachelor_plus"] if family == "education" else []):
            share = f"{field}_share"
            for cohort, frame in trend_samples(p, [field, share]):
                for year, g in frame.groupby("year"):
                    structures.append(structure_record(g, year, cohort, family, field))
        for cohort, frame in trend_samples(p.loc[p[f"closed_{family}"]], categories):
            for year, g in frame.groupby("year"):
                for field in categories:
                    closure.append(structure_record(g, year, cohort, family, field))
    return {"digital_trends": pd.DataFrame(values), "employment_trends": pd.DataFrame(work),
            "employment_adjacent": pd.DataFrame(samples), "structure_trends": pd.DataFrame(structures),
            "closed_structure": pd.DataFrame(closure)}


def structure_record(frame, year, cohort, family, field):
    members, total = frame[field], frame.y_employees
    return {"year": year, "cohort": cohort, "family": family, "field": field, **counts(frame),
            "employees_in_denominator": total.sum(), "category_employees": members.sum(),
            "mean_category_employees": members.mean(), "mean_firm_share": (members / total).mean(),
            "employee_weighted_share": members.sum() / total.sum()}


def digital_groups(p, field):
    values = p[field]
    if field == "x_tech_breadth":
        return values.astype("Int8").astype("string")
    if field == COMPOSITE:
        annual = values.groupby(p.year).transform(lambda x: 1 + pd.qcut(x, 5, labels=False, duplicates="drop"))
        return "Q" + annual.astype("Int8").astype("string")
    ranked = annual_bins(values.where(values.gt(0)), p.year, 5)
    return ranked.mask(values.eq(0), "0")


def group_comparisons(p):
    rows = []
    for field in DIGITAL:
        groups = digital_groups(p, field)
        for year, subset in [("all", p), *p.groupby("year")]:
            for group, g in subset.groupby(groups):
                for outcome in ["y_employees", "y_log_employees", *CORE_Y]:
                    available = g.loc[g[outcome].notna()]
                    show = len(available) >= MIN_VALUE_GROUP
                    rows.append({"year": year, "measure": field, "group": group, "outcome": outcome,
                                 "group_n": len(g), **counts(available),
                                 "median_treatment": available[field].median() if show else np.nan,
                                 "mean": available[outcome].mean() if show else np.nan,
                                 "median": available[outcome].median() if show else np.nan})
    return pd.DataFrame(rows)


def correlation_rows(frame, fields, kind):
    pearson, spearman = frame[fields].corr(min_periods=MIN_VALUE_GROUP), frame[fields].corr(
        method="spearman", min_periods=MIN_VALUE_GROUP,
    )
    pairs = frame[fields].notna().astype("int64")
    n = pairs.T @ pairs
    return [{"context": kind, "left": x, "right": y, "n": n.loc[x, y],
             "pearson": pearson.loc[x, y], "spearman": spearman.loc[x, y]}
            for i, x in enumerate(fields) for y in fields[i:]]


def first_differences(p):
    fields = [*DIGITAL, "y_employees", "y_log_employees", "y_bachelor_plus",
              *EDUCATION, *OCCUPATION, *CORE_Y[1:],
              *[f"{field}_share" for field in EDUCATION + OCCUPATION]]
    before = previous_year(p, list(dict.fromkeys(fields)))
    return p[before.columns] - before


def explore(p, differences):
    correlations = correlation_rows(
        p, [*DIGITAL, "y_log_employees", *CORE_Y, "z_size", "z_roa", "z_leverage", "z_growth",
            "z_capital_intensity", "z_cashflow_ratio", "z_listing_age", "z_top1_share",
            "z_rd_investment_intensity", "z_capex_ratio", "z_labor_cost_ratio"], "levels",
    )
    change = differences[[TEXT, "y_log_employees", *CORE_Y[1:]]].rename(columns={"y_log_employees": CORE_Y[0]})
    for x in DIGITAL:
        selected = change[CORE_Y].assign(**{x: differences[x]})
        correlations.extend(row for row in correlation_rows(selected, [x, *CORE_Y], "adjacent_change")
                            if row["left"] == x and row["right"] != x)
    binned = []
    for field in (TEXT, COMPOSITE):
        delta = differences[field]
        bins = pd.Series(pd.NA, index=p.index, dtype="string")
        bins.loc[delta.abs().le(1e-12)] = "0"
        for eligible, sign in [(delta.lt(-1e-12), "N"), (delta.gt(1e-12), "P")]:
            bins.loc[eligible] = pd.cut(delta.loc[eligible].rank(method="average", pct=True), np.linspace(0, 1, 5),
                                        labels=[f"{sign}{i}" for i in range(1, 5)]).astype("string")
        for outcome in CORE_Y:
            for group, g in change.loc[change[outcome].notna()].groupby(bins):
                binned.append({"measure": field, "group": group, "outcome": outcome, "n": len(g),
                               "median_digital_change": delta.loc[g.index].median(), "mean_outcome_change": g[outcome].mean(),
                               "median_outcome_change": g[outcome].median()})
    slices = []
    for dimension in ["sector", "size_group", "capital_group"]:
        for group, g in p.groupby(dimension):
            for field in [*DIGITAL, "y_employees", *CORE_Y]:
                valid = g.loc[g[field].notna()]
                show = len(valid) >= MIN_VALUE_GROUP
                slices.append({"dimension": dimension, "group": group, "label": SECTORS.get(group, group),
                               "denominator": len(g), "field": field, **counts(valid),
                               "median": valid[field].median() if show else np.nan, "mean": valid[field].mean() if show else np.nan})
    links = []
    x_valid = differences[TEXT].notna()
    for field in ["y_bachelor_plus", *EDUCATION[:-1], *OCCUPATION[:-1]]:
        share = f"{field}_share"
        pair = differences.loc[x_valid, [TEXT, "y_employees", field, share]].dropna()
        pair["employment_change"] = np.sign(pair.y_employees).map({-1: "contraction", 0: "unchanged", 1: "expansion"})
        for group, g in pair.groupby("employment_change"):
            links.append({"category": field, "employment_change": group, "n": len(g),
                          "mean_total_change": g.y_employees.mean(), "mean_category_change": g[field].mean(),
                          "mean_share_change": g[share].mean(), "share_down_count_up": (g[share].lt(0) & g[field].gt(0)).sum(),
                          "share_up_count_down": (g[share].gt(0) & g[field].lt(0)).sum()})
    return {"digital_groups": group_comparisons(p), "correlations": pd.DataFrame(correlations),
            "binned_changes": pd.DataFrame(binned), "sector_and_size_profiles": pd.DataFrame(slices),
            "employment_linkages": pd.DataFrame(links)}


def composition_decomposition(p, differences, complete):
    rows = []
    fields = ["y_employees", *EDUCATION, *OCCUPATION, "closed_education", "closed_occupation",
              "q_education", "q_occupation", TEXT]
    prior = previous_year(p, fields)
    x_valid = differences[TEXT].notna()
    delta_total = differences.y_employees
    for family, categories in STRUCTURES.items():
        quality = "q_education" if family == "education" else "q_occupation"
        closed = f"closed_{family}"
        good = p[closed] & prior[closed].eq(True) & x_valid
        history_recovered = p[quality].eq("recovered") | prior[quality].eq("recovered")
        for sample, mask in [("all", good), ("complete_lag_controls", good & complete),
                             ("neither_year_recovered", good & ~history_recovered)]:
            selected = p.loc[mask, KEY].assign(
                employment_change=np.sign(delta_total.loc[mask]).map({-1: "contraction", 0: "unchanged", 1: "expansion"}),
            )
            selections = [("all", selected)]
            if sample == "all":
                change = differences.loc[selected.index, TEXT].gt(0)
                selections.extend([("increased", selected.loc[change]), ("flat_or_decreased", selected.loc[~change])])
            for direction, subset in selections:
                for label, g in [("all", subset), *subset.groupby("employment_change")]:
                    rows.extend(decompose_group(p, prior, delta_total, history_recovered, g, categories,
                                                family, sample, direction, label))
    return pd.DataFrame(rows)


def decompose_group(p, prior, delta_total, recovered, g, categories, family, sample, direction, label):
    after, before = p.loc[g.index], prior.loc[g.index]
    info = {"family": family, "sample": sample, "digitization_change": direction, "employment_change": label,
            **counts(g), "n_with_recovery_either_year": int(recovered.loc[g.index].sum())}
    show = len(g) >= MIN_VALUE_GROUP
    rows = []
    for field in categories:
        s0 = safe_ratio(before[field], before.y_employees)
        s1 = safe_ratio(after[field], after.y_employees)
        scale = (s0 + s1) / 2 * delta_total.loc[g.index]
        mix = (s1 - s0) * (after.y_employees + before.y_employees) / 2
        change = after[field] - before[field]
        np.testing.assert_allclose((scale + mix).to_numpy(float), change.to_numpy(float), atol=1e-7)
        rows.append({**info, "category": field, "total_employment_change": delta_total.loc[g.index].sum() if show else np.nan,
                     "category_change": change.sum() if show else np.nan, "scale_component": scale.sum() if show else np.nan,
                     "mix_component": mix.sum() if show else np.nan})
    return rows
