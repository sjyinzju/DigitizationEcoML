import numpy as np
import pandas as pd

from research.empirical.common import difference, fit_linear


def test_difference_uses_exact_year_and_prior_controls():
    data = pd.DataFrame({
        "stock_code": ["000001"] * 3 + ["000002"] * 2,
        "year": [2015, 2017, 2018, 2016, 2017],
        "y": [20, 25, 31, 15, 19], "D": [1., 4., 7., 1., 2.],
        "lag1_z_size": [2., 5., 11., 6., 7.],
    })
    result = difference(data, "y", "D", ["lag1_z_size"])
    assert result.year.tolist() == [2018, 2017]
    np.testing.assert_array_equal(result.y, [6., 4.])
    np.testing.assert_array_equal(result.D, [3., 1.])
    np.testing.assert_array_equal(result.prev_lag1_z_size, [5., 6.])
    np.testing.assert_array_equal(result.delta_lag1_z_size, [6., 1.])


def test_absorbed_cluster_estimate_matches_explicit_effects():
    rng = np.random.default_rng(42)
    data = pd.DataFrame([(f"{i:06}", year) for i in range(12) for year in range(2015, 2020)
                         if (i + year) % 4], columns=["stock_code", "year"])
    data["control"] = rng.normal(size=len(data))
    data["D"] = rng.normal(size=len(data))
    data["y"] = (1.5 * data.D + .3 * data.control + data.year.div(8)
                 + data.stock_code.astype(int) + rng.normal(size=len(data)))
    dummies = pd.get_dummies(data[["stock_code", "year"]].astype(str), drop_first=True)
    x = np.column_stack([data.D, data.control, np.ones(len(data)), dummies]).astype(float)
    y = data.y.to_numpy()
    explicit = np.linalg.lstsq(x, y, rcond=None)[0]
    resid = y - x @ explicit
    groups = len(data.stock_code.unique())
    by_firm = pd.DataFrame(x * resid[:, None]).groupby(data.stock_code).sum().to_numpy()
    bread = np.linalg.inv(x.T @ x)
    correction = groups / (groups - 1) * (len(data) - 1) / (len(data) - 7)
    se = np.sqrt((bread @ by_firm.T @ by_firm @ bread)[0, 0] * correction)
    estimate = fit_linear(data, "y", "D", ["control"], ["stock_code", "year"])[0]
    np.testing.assert_allclose([estimate["estimate"], estimate["se"]], [explicit[0], se], rtol=1e-8)
