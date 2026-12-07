import numpy as np
import pandas as pd

from digitization_ecoml.common import contracts
from digitization_ecoml.composite import CHANGE, COMPOSITE, add_composite
from digitization_ecoml.controls import comparable_revenue, select_financial, select_rd_expense, selected_holders
from digitization_ecoml.employment import reconcile_group
from digitization_ecoml.features import add_features
from digitization_ecoml.modeling import TrainingQuantileClip


def test_composite_uses_complete_panel_midranks_and_exact_neighbors():
    panel = pd.DataFrame({
        "stock_code": ["000001"] * 4 + ["000002"] * 2,
        "year": [2015, 2016, 2018, 2019, 2015, 2016],
        "x_text_intensity": [0, .1, .1, .2, .2, .1],
        "x_tech_breadth": [0, 1, 1, 2, 2, 1],
        "x_digital_asset_share": [0, .2, .1, .1, .2, np.nan],
        "q_digital_asset": ["ok", "ok", "recalculated", "conflict", "ok", "unavailable"],
    })
    result = add_composite(panel)
    np.testing.assert_allclose(result.x_tech_score, [12.5, 50, 50, 87.5, 87.5, 50])
    np.testing.assert_allclose(result.x_asset_score, [12.5, 75, 37.5, np.nan, 75, np.nan])
    np.testing.assert_allclose(result[COMPOSITE], [12.5, 175 / 3, 137.5 / 3, np.nan, 250 / 3, np.nan])
    np.testing.assert_allclose(result[CHANGE], [np.nan, 175 / 3 - 12.5, np.nan, np.nan, np.nan, np.nan])
    assert result.x_digital_no_asset.isna().equals(result[COMPOSITE].isna())


def test_dynamic_features_respect_exact_year_and_zero_denominator():
    frame = pd.DataFrame({
        "stock_code": ["000001"] * 4,
        "year": [2014, 2016, 2017, 2018],
        "x_ai": [1, 0, 1, 1],
        "y_employees": [5, 10, 15, 30],
        "y_technical": [1, 0, 2, 4],
        "z_employee_cash_paid": [100, 100, 100, 100],
        "z_fixed_assets": [100, 100, 100, 100],
        "x_digital_assets": [8, 8, 8, 8],
        "z_total_assets": [50, 50, 50, 50],
    })
    result = add_features(frame, {
        "ai_adopted": ["new_adoption", "x_ai"],
        "employees_prior": ["lag", "y_employees"],
        "technical_growth": ["growth", "y_technical"],
    })
    assert result.employees_prior.isna().tolist() == [True, True, False, False]
    assert result.ai_adopted.iloc[2:].tolist() == [1, 0]
    assert pd.isna(result.technical_growth.iloc[2])
    assert result.technical_growth.iloc[3] == 1
    assert result.z_labor_cost_per_employee.iloc[2] == 8


def test_employment_keeps_zero_blank_and_corrected_other_distinct():
    frame = pd.DataFrame({
        "y_employees": [100, 100, 100],
        "production": [60, 0, np.nan],
        "technical": [40, np.nan, np.nan],
        "other": [50, np.nan, np.nan],
        "_raw_production_share": [60, 0, 40],
        "_raw_technical_share": [40, np.nan, np.nan],
        "_raw_other_share": [50, np.nan, np.nan],
    })
    audit = {}
    reconcile_group(frame, ["production", "technical", "other"], "occupation", 100, .00005, frame.index >= 0, audit)
    assert frame.q_occupation.tolist() == ["other_conflict", "partial", "recovered"]
    assert frame.loc[0, "technical_share"] == .4
    assert pd.isna(frame.loc[0, "other_share"])
    assert frame.loc[1, "production_share"] == 0
    assert pd.isna(frame.loc[1, "technical_share"])
    assert frame.loc[2, "production"] == 40
    assert frame.loc[2, "production_share"] == .4


def test_closed_disclosure_recovers_zero_only_where_all_workers_are_accounted_for():
    frame = pd.DataFrame({
        "y_employees": [100, 100, 100],
        "production": [np.nan, np.nan, np.nan],
        "technical": [70, 70, 70],
        "other": [30, 25, 30],
        "_raw_production_share": [np.nan] * 3,
        "_raw_technical_share": [70, 70, 65],
        "_raw_other_share": [30, 25, 30],
    })
    reconcile_group(frame, ["production", "technical", "other"], "occupation", 100, .00005, frame.index >= 0, {})
    assert frame.loc[0, "production"] == 0
    assert frame.loc[0, "production_share"] == 0
    assert pd.isna(frame.loc[1, "production"])
    assert pd.isna(frame.loc[2, "production"])


def test_report_versions_keep_annual_consolidated_original():
    sample, cfg = (contracts()[2][section] for section in ("sample", "financial"))
    frame = pd.DataFrame({
        "stock_code": ["000001"] * 5, "end_date": ["20201231"] * 4 + ["20200930"],
        "ann_date": ["20210401", "20210401", "20210101", "20220101", "20201105"],
        "f_ann_date": ["20210401", "20210401", "20210101", "20220101", "20201105"],
        "report_type": ["1", "5", "6", "1", "1"], "end_type": ["4", "4", "4", "4", "3"],
        "update_flag": ["1", "0", "1", "1", "1"], "_ingested_at": pd.Timestamp("2026-01-01"),
        "z_revenue": [101, 100, 25, 107, 77],
    })
    chosen = select_financial(frame, "income", ["z_revenue"], sample, cfg)
    assert chosen.z_revenue.tolist() == [100]
    assert chosen._income_public.tolist() == [pd.Timestamp("2021-04-01")]


def test_holder_versions_remain_separate():
    sample, cfg = (contracts()[2][section] for section in ("sample", "financial"))
    frame = pd.DataFrame({
        "stock_code": ["000001"] * 5, "end_date": ["20191231"] * 5,
        "ann_date": ["20200330", "20200330", "20200330", "20200430", "20200430"],
        "_batch_id": ["old", "first", "first", "later", "later"],
        "_ingested_at": pd.to_datetime(["2024-01-01", "2025-01-01", "2025-01-01", "2025-01-01", "2025-01-01"]),
        "holder_name": ["甲", "甲", "乙", "丙", "丁"],
        "hold_amount": [20, 25, 15, 90, 10], "hold_ratio": [20, 25, 15, 90, 10],
    })
    result, _ = selected_holders(frame, sample, cfg)
    assert result.z_top1_share.tolist() == [.25]
    assert result._top1_public.tolist() == [pd.Timestamp("2020-03-30")]


def test_two_holder_lists_need_the_same_total_share_denominator():
    sample, cfg = (contracts()[2][section] for section in ("sample", "financial"))
    rows = []
    for code in ("999901", "999902"):
        for i in range(12):
            amount = 240 - 10 * i
            ratio = amount / 10
            if code == "999902" and i == 11:
                ratio *= 2
            rows.append((code, "20191231", "20200330", "one", pd.Timestamp("2021-01-01"),
                         f"股东{i}", amount, ratio))
    frame = pd.DataFrame(rows, columns=[
        "stock_code", "end_date", "ann_date", "_batch_id", "_ingested_at", "holder_name", "hold_amount", "hold_ratio",
    ])
    result, audit = selected_holders(frame, sample, cfg)
    assert result.stock_code.tolist() == ["999901"]
    assert result.z_top1_share.tolist() == [.24]
    assert audit["通过共同总股本核对的双名单企业年"] == 1


def test_financial_revenue_uses_consolidated_heading():
    cfg = contracts()[2]["financial"]
    ids = pd.DataFrame({"stock_code": ["999901", "999902", "999903"], "year": [2022] * 3,
                        "is_financial": [False, False, True]})
    reports = pd.DataFrame({
        "stock_code": ids.stock_code, "end_date": ["20221231"] * 3,
        "comp_type": ["1", "7", "1"], "z_revenue": [100, 2, 3],
        "_income_total_revenue": [105, 80, np.nan],
    })
    values = comparable_revenue(reports, ids, cfg).z_operating_revenue
    assert values.iloc[:2].tolist() == [100, 80]
    assert pd.isna(values.iloc[2])


def test_winsor_points_remain_fixed_on_validation():
    clip = TrainingQuantileClip((.1, .9)).fit(np.array([[0.], [10.]]))
    assert clip.transform(np.array([[-100.], [100.]])).ravel().tolist() == [1., 9.]


def test_comparative_rd_can_fill_level_without_leaking_into_earlier_lag():
    sample, cfg = (contracts()[2][section] for section in ("sample", "financial"))
    reports = pd.DataFrame({
        "stock_code": ["999901"], "end_date": ["20171231"], "ann_date": ["20190330"],
        "f_ann_date": ["20190330"], "report_type": ["4"], "end_type": ["4"], "update_flag": ["1"],
        "_ingested_at": [pd.Timestamp("2026-01-01")], "_supplement": [True], "z_rd_expense": [123.0],
    })
    chosen = select_rd_expense(reports, sample, cfg)
    assert chosen.z_rd_expense.tolist() == [123]
    frame = pd.DataFrame({
        "stock_code": ["999901"] * 2, "year": [2017, 2018], "y_employees": [10, 12],
        "z_employee_cash_paid": [1000, 1200], "z_fixed_assets": [100, 120],
        "x_digital_assets": [8, 8], "z_total_assets": [200, 300], "z_rd_intensity": [.1, .15],
        "_rd_expense_public": pd.to_datetime(["2019-03-30", "2019-03-30"]),
    })
    recipes = {"z_rd_intensity_lag1": ["lag", "z_rd_intensity"], "y_employees_lag1": ["lag", "y_employees"]}
    dynamic = add_features(frame, recipes, {"z_rd_intensity_lag1": "_rd_expense_public"})
    assert pd.isna(dynamic.z_rd_intensity_lag1.iloc[1])
    assert dynamic.y_employees_lag1.iloc[1] == 10
