import numpy as np
import pandas as pd

from digitization_ecoml.composite import dimension_scores
from research.empirical import q42, q43
from research.empirical.common import KEY


def test_forecast_reference_midrank_uses_only_complete_training_records():
    data = pd.DataFrame({"x_text_intensity": [0, 1, 3, 1, 9],
                         "x_tech_breadth": [0, 1, 2, 1, 4],
                         "x_digital_asset_share": [0, .2, .1, .2, .5],
                         "q_digital_asset": ["ok", "recalculated", "conflict", "ok", "ok"]})
    scores = dimension_scores(data, data.iloc[:3])
    np.testing.assert_array_equal(scores.iloc[[0, 1, 3, 4]].to_numpy(),
                                  [[25.] * 3, [75.] * 3, [75.] * 3, [100.] * 3])
    assert pd.isna(scores.x_asset_score.iloc[2])


def test_forecast_keeps_firms_without_formal_target_and_masks_late_inputs():
    years = [2019, 2020, 2021]
    history = pd.DataFrame({"stock_code": ["000001"] * 3, "year": years,
                            "delist_date": pd.Timestamp("2021-07-01"),
                            "_annual_public": pd.to_datetime(["2020-04-20", "2021-04-30", "2022-07-01"]),
                            "q_financial": "ok", "z_industry": "C35"})
    for field, dates in q42.FINANCIAL_DATES.items():
        history[field] = 1.
        for date in dates:
            history[date] = history._annual_public
    history.loc[1, "_balancesheet_public"] = pd.Timestamp("2021-07-02")
    employment = history[KEY].assign(**{field: [100., 110., 105.] for field in q42.COUNTS},
                                    **{field: [.5, .55, .50] for field in q42.SHARES})
    config = {"q4_forecast": {"first_target_year": 2020, "last_target_year": 2022, "month_day": "0630"},
              "controls": {"core": [*q42.FINANCIAL_DATES, "z_industry"], "categorical": ["z_industry"]}}
    sample, inputs = q42.forecast_sample(history, employment, history[KEY].iloc[:2], config)
    assert sample.available_total_risk.tolist() == [True, True, False]
    assert sample.left_before_forecast.tolist() == [False, False, True]
    assert sample.in_formal_panel.tolist() == [True, False, False]
    assert sample.loc[1, "total_risk"] == 1
    assert sample.loc[1, "total_loss"] == 5
    assert sample.loc[1, "label_public"] > pd.Timestamp("2022-06-30")
    assert pd.isna(inputs.loc[1, "z_size"])
    assert inputs.loc[1, "z_growth"] == 1.
    assert pd.isna(inputs.loc[0, "y_employees_change"])


def test_service_quota_accounts_for_duplicated_firms_in_rank_order():
    np.testing.assert_array_equal(q43.select_weights(np.array([0, 2, 1, 3]), 4), [0, 2, 1, 1])
    sample = pd.DataFrame({"stock_code": [f"{i:06}" for i in range(10)], "year": 2022,
                           "size": np.arange(10), "initial_digital": np.arange(10),
                           "historical_growth": np.arange(10), "prediction": np.arange(10),
                           "loss_prediction": np.arange(10), "observed": [0] * 8 + [1, 1],
                           "prior_count": 50, "loss_actual": [0] * 8 + [5, 20]})
    total = q43.risk_totals(q43.risk_blocks(sample), .2, np.ones(10, dtype=int))["pooled"]
    selection = q43.risk_measures(total["S4"], total["S0"])
    assert selection["n_served"] == 2
    assert selection["risk_coverage"] == selection["loss_coverage"] == selection["precision"] == 1
    assert selection["risk_lift_vs_random"] == selection["loss_lift_vs_random"] == 5
