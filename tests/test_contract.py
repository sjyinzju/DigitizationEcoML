import numpy as np
import pandas as pd

from digitization_ecoml.common import contracts
from digitization_ecoml.controls import select_financial, selected_holders
from digitization_ecoml.employment import reconcile_group
from digitization_ecoml.features import add_features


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
    assert frame.q_occupation.tolist() == ["other_conflict", "partial", "partial"]
    assert frame.loc[0, "technical_share"] == .4
    assert pd.isna(frame.loc[0, "other_share"])
    assert frame.loc[1, "production_share"] == 0
    assert pd.isna(frame.loc[1, "technical_share"])
    assert pd.isna(frame.loc[2, "production"])
    assert frame.loc[2, "production_share"] == .4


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
