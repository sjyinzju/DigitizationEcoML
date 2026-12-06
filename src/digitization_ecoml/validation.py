import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.utils.validation import check_X_y

from .common import KEY, TYPES, require_unique, safe_ratio


def check(condition, subject):
    if not condition:
        raise ValueError(f"验收失败：{subject}")


def same_values(actual, expected, subject):
    left = actual.to_numpy(dtype=float, na_value=np.nan)
    right = expected.to_numpy(dtype=float, na_value=np.nan)
    check(np.allclose(left, right, equal_nan=True, atol=1e-10, rtol=1e-10), subject)


def check_employment(frame, sources, processing):
    total = frame.y_employees
    eps = processing["employment"]["share_rounding_tolerance"]
    check(total.dropna().gt(0).all(), "员工总数为正整数")
    for group in ("education", "occupation"):
        columns = list(sources["employment"][group])
        shares = [name + "_share" for name in columns]
        for name, share in zip(columns, shares):
            check(frame[name].dropna().ge(0).all() and not frame[name].gt(total).any(), name)
            observed = frame[name].notna() & total.notna()
            same_values(frame.loc[observed, share], frame.loc[observed, name] / total[observed], share)
        check(not frame[columns].sum(axis=1, min_count=1).gt(total).any(), f"{group} 人数合计")
        check(not frame[shares].sum(axis=1, min_count=1).gt(1 + len(shares) * eps).any(), f"{group} 份额合计")
    tertiary = frame[["y_postgraduate_share", "y_bachelor_share"]].sum(axis=1, min_count=2)
    verified = tertiary.notna()
    same_values(frame.loc[verified, "y_bachelor_plus_share"], tertiary[verified], "本科及以上合计")


def check_digital(frame, config):
    text = config["text_dimensions"]
    tech = config["technology_dimensions"]
    same_values(frame.x_text_intensity, frame[text].sum(axis=1, min_count=len(text)), "文本强度四项之和")
    same_values(frame.x_tech_breadth, frame[tech].sum(axis=1, min_count=len(tech)), "六类技术广度")
    same_values(frame.x_digital_asset_share, safe_ratio(frame.x_digital_assets, frame.x_intangible_assets), "无形资产金额与比例")
    bins = frame.groupby(["year", "_text_industry"]).x_text_intensity
    expected = safe_ratio(bins.rank(method="average") - 1, bins.transform("count") - 1)
    same_values(frame.x_industry_percentile, expected, "行业分位数参照合资格文本全集")


def check_time(panel, x, y, z, processing):
    sample, finance = processing["sample"], processing["financial"]
    bounds = pd.Timestamp(f"{sample['first_year']}-01-01"), pd.Timestamp(f"{sample['last_year']}-12-31")
    period = pd.to_datetime(panel.year.astype(str) + sample["annual_suffix"], format="%Y%m%d")
    listed = pd.to_datetime(panel.list_date)
    delisted = pd.to_datetime(panel.delist_date)
    check((listed.le(period) & (delisted.isna() | delisted.gt(period))).all(), "财年末上市资格")
    check(period.between(*bounds).all(), "正式期时间范围")
    financial_period = pd.to_datetime(z.year.astype(str) + sample["annual_suffix"], format="%Y%m%d")
    for endpoint, consolidated in (("income", True), ("balancesheet", True), ("cashflow", True),
                                  ("rd_expense", True), ("top1", False), ("rd", False), ("annual", False)):
        released = z[f"_{endpoint}_public"]
        cutoff_year = z.year + finance["latest_disclosure_year_offset"]
        if consolidated:
            cutoff_year += z.year.eq(sample["first_history_year"]) * finance["earliest_history_extra_years"]
            col = z[f"_{endpoint}_report_type"]
            accepted = col.isin(finance["consolidated_report_types"])
            if endpoint == "rd_expense":
                retrospective = col.eq("4") & z.year.isin(finance["comparative_rd_years"])
                accepted |= retrospective
                cutoff_year = cutoff_year.mask(retrospective, z.year + finance["comparative_rd_window"])
            check((col.isna() | accepted).all(), f"{endpoint} 合并报表类型")
        cutoff = pd.to_datetime(cutoff_year.astype(str) + sample["annual_suffix"], format="%Y%m%d")
        check((released.isna() | (released.gt(financial_period) & released.le(cutoff))).all(), f"{endpoint} 年度披露窗口")

    base = z.merge(y, on=KEY, how="left", validate="one_to_one").merge(x, on=KEY, how="left", validate="one_to_one")
    date_cols = processing["dynamic_disclosures"]
    inputs = [source for _, source in processing["dynamic"].values()]
    dyn_fields = list(dict.fromkeys([*inputs, *date_cols.values()]))
    lag = panel[KEY].merge(
        base[[*KEY, *dyn_fields]].assign(year=base.year + 1),
        on=KEY, how="left", validate="one_to_one",
    )
    for field, (operation, source) in processing["dynamic"].items():
        current, prior = panel[source], lag[source]
        if operation == "lag":
            expected = prior
        elif operation == "difference":
            expected = current - prior
        elif operation == "growth":
            expected = safe_ratio(current, prior) - 1
        elif operation == "log_growth":
            expected = np.log(current.where(current.gt(0))) - np.log(prior.where(prior.gt(0)))
        elif operation == "log1p_change":
            expected = np.log1p(current.where(current.ge(0))) - np.log1p(prior.where(prior.ge(0)))
        else:
            expected = (prior.eq(0) & current.eq(1)).where(prior.notna() & current.notna())
        if field in date_cols:
            expected = expected.where(lag[date_cols[field]].le(period))
        same_values(panel[field], expected, f"{field} 精确对齐 t-1")
    safe = safe_ratio(panel.x_digital_assets, panel.z_total_assets).where(panel.x_digital_assets.le(panel.z_total_assets))
    same_values(panel.x_digital_asset_intensity, safe, "数字无形资产总资产比")
    same_values(panel.z_capital_per_employee, safe_ratio(panel.z_fixed_assets, panel.y_employees), "人均资本")
    headcount = (panel.y_employees + lag.y_employees) / 2
    same_values(panel.z_labor_cost_per_employee, safe_ratio(panel.z_employee_cash_paid, headcount), "人均职工现金支出")

    prior_z = z[[*KEY, "z_total_assets", "z_operating_revenue", "_income_public", "_balancesheet_public"]].copy()
    prior_z["year"] += 1
    prior_z = z[KEY].merge(prior_z, on=KEY, how="left", validate="one_to_one")
    assets = prior_z.z_total_assets.where(prior_z._balancesheet_public.le(z[["_income_public", "_balancesheet_public"]].max(axis=1)))
    revenues = prior_z.z_operating_revenue.where(prior_z._income_public.le(z._income_public))
    same_values(z.z_roa, safe_ratio(z.z_net_profit, (z.z_total_assets + assets) / 2), "ROA 使用相邻且已披露的资产")
    same_values(z.z_growth, safe_ratio(z.z_operating_revenue, revenues) - 1, "营收增长使用相邻且已披露的可比收入")
    for output, numerator, denominator in (
        ("z_leverage", "z_total_liabilities", "z_total_assets"),
        ("z_capital_intensity", "z_fixed_assets", "z_total_assets"),
        ("z_cashflow_ratio", "z_operating_cashflow", "z_total_assets"),
        ("z_rd_intensity", "z_rd_expense", "z_operating_revenue"),
        ("z_rd_investment_intensity", "z_rd_investment", "z_operating_revenue"),
        ("z_capex_ratio", "z_capex", "z_total_assets"),
        ("z_labor_cost_ratio", "z_employee_cash_paid", "z_operating_revenue"),
    ):
        same_values(z[output], safe_ratio(z[numerator], z[denominator]), output)
    same_values(z.z_size, np.log(z.z_total_assets), "规模采用人民币元总资产的自然对数")
    same_values(z.z_listing_age, np.log1p(z.year - pd.to_datetime(z.list_date).dt.year), "上市年限自然对数")


def validate_dataset(data, fields, sources, processing):
    path = data / "final/firm_year_panel.parquet"
    schema = pq.read_schema(path)
    check(schema.names == fields.field.tolist(), "Parquet 字段顺序及名称与契约完全对应")
    check(all(schema.field(row.field).type == TYPES[row.type] for row in fields.itertuples()), "Parquet 字段类型")
    dictionary = pd.read_csv(data / "final/data_dictionary.csv", keep_default_na=False)
    check(fields.equals(dictionary), "数据字典字段及元数据逐项对应")
    panel = pd.read_parquet(path)
    x, y, z = (pd.read_parquet(data / f"processed/{name}.parquet") for name in ("digital", "employment", "controls"))
    for data_frame, label in ((panel, "面板"), (x, "数字化"), (y, "就业"), (z, "控制变量")):
        require_unique(data_frame, label)
        check(data_frame.stock_code.str.fullmatch(r"[0-9]{6}").all(), f"{label} 六位字符串代码")
        check(not np.isinf(data_frame.select_dtypes(include="number").to_numpy(dtype=float, na_value=np.nan)).any(), f"{label} 无无穷值")
    periods = processing["sample"]
    valid_years = set(range(periods["first_year"], periods["last_year"] + 1))
    check(set(panel.year) == valid_years, "正式九个财年均有记录")
    check(panel.notna().any().all(), "每个约定字段都有有效观测")
    share_columns = fields.loc[fields.unit.eq("比例") & ~fields.field.eq("x_text_intensity"), "field"]
    check(all(panel[col].dropna().between(0, 1).all() for col in share_columns), "结构性份额均在 [0,1]")
    check(panel.x_text_diversity.dropna().between(0, 1).all(), "归一化香农熵在 [0,1]")
    check(all(panel[col].dropna().isin([0, 1]).all() for col in fields.loc[fields.unit.eq("二值"), "field"]), "技术标记为 0/1")
    for fields_to_check, kind in (
        (("q_education", "q_occupation"), "education_occupation"),
        (("q_digital_asset",), "digital_asset"), (("q_financial",), "financial"),
    ):
        check(all(panel[col].isin(processing["quality"][kind]).all() for col in fields_to_check), f"状态取值 {kind}")
    common = y.merge(x, on=KEY, how="inner", validate="one_to_one")
    outcomes = fields.loc[fields.group.eq("Y") & fields.role.ne("动态"), "field"].tolist()
    measures = [field for cols in processing["digital"]["valid_measurements"].values() for field in cols]
    valid = common.year.isin(valid_years) & common[outcomes].notna().any(axis=1) & common[measures].notna().any(axis=1)
    expected = pd.MultiIndex.from_frame(common.loc[valid, KEY])
    actual = pd.MultiIndex.from_frame(panel[KEY])
    check(len(expected) == len(actual) and actual.difference(expected).empty,
          "面板严格对应可用就业和数字化的合资格交集")
    check_employment(y, sources, processing)
    check_employment(panel, sources, processing)
    check_digital(x, processing["digital"])
    check_time(panel, x, y, z, processing)

    with duckdb.connect() as con:
        rows, firms, years = con.execute(
            "SELECT count(*), count(DISTINCT stock_code), count(DISTINCT year) FROM read_parquet(?)",
            [str(path)],
        ).fetchone()
        check((rows, firms, years) == (len(panel), panel.stock_code.nunique(), len(valid_years)), "DuckDB Parquet 读取")
        sample = con.execute(
            """SELECT x_text_intensity, z_size_lag1, y_technical_share
               FROM read_parquet(?) WHERE x_text_intensity IS NOT NULL
               AND z_size_lag1 IS NOT NULL AND y_technical_share IS NOT NULL""", [str(path)],
        ).df()
    predictor = ColumnTransformer([("research_fields", "passthrough", ["x_text_intensity", "z_size_lag1"])])
    design, outcome = check_X_y(predictor.fit_transform(sample), sample.y_technical_share)
    return {"rows": rows, "firms": firms, "fields": len(schema), "years": years, "sklearn_rows": len(outcome), "sklearn_features": design.shape[1]}
