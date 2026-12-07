"""Published aggregate checks and coverage for the common digital index."""

import numpy as np
import pandas as pd

from digitization_ecoml.composite import CHANGE, COMPOSITE, DIMENSIONS, LAG, valid_dimensions
from digitization_ecoml.features import previous_year

from analysis import MIN_VALUE_GROUP, SECTORS, correlation_rows, counts, variation


def measurement_tables(panel):
    scores = list(DIMENSIONS.values())
    valid = valid_dimensions(panel)
    complete = valid.all(axis=1)
    reference = panel.loc[complete]
    assert panel[COMPOSITE].notna().equals(complete)
    assert panel[scores].notna().all(axis=1).equals(complete)
    np.testing.assert_allclose(reference[COMPOSITE], reference[scores].mean(axis=1), atol=1e-12)
    np.testing.assert_allclose(reference[scores].mean(), 50, atol=1e-12)
    for raw, score in DIMENSIONS.items():
        assert panel.loc[valid[raw]].groupby(raw)[score].nunique().max() == 1
    changes = panel[scores] - previous_year(panel, scores)
    np.testing.assert_allclose(panel[CHANGE], changes.mean(axis=1, skipna=False), atol=1e-12)
    assert panel[CHANGE].notna().equals(complete & panel[LAG].notna())

    coverage = []
    groups = {"all": pd.Series("all", index=panel.index), "year": panel.year, "sector": panel.sector,
              "annual_size_quintile": panel.size_group, "financial": panel.is_financial, "st_pt": panel.is_st}
    for dimension, labels in groups.items():
        for group, frame in panel.groupby(labels, dropna=False):
            scope = valid.loc[frame.index]
            asset_only = scope.iloc[:, :2].all(axis=1) & ~scope.iloc[:, 2]
            yes, loss = frame.loc[complete], frame.loc[asset_only]
            record = {"dimension": dimension, "group": group, "label": SECTORS.get(group, group),
                      **counts(frame), "reference_n": len(yes), "reference_firms": yes.stock_code.nunique(),
                      "reference_share": len(yes) / len(frame), "asset_only_loss_n": len(loss),
                      "asset_only_loss_firms": loss.stock_code.nunique(),
                      "asset_only_never_covered_firms": loss.loc[~loss.stock_code.isin(reference.stock_code), "stock_code"].nunique()}
            record.update({f"missing_{field}": int((~scope[field]).sum()) for field in DIMENSIONS})
            for label, subset in [("reference", yes), ("asset_only_loss", loss)]:
                if len(subset) >= MIN_VALUE_GROUP:
                    record.update({f"{label}_median_employees": subset.y_employees.median(),
                                   f"{label}_median_total_assets_yuan": subset.z_total_assets.median()
                                   if subset.z_total_assets.count() >= MIN_VALUE_GROUP else np.nan,
                                   f"{label}_financial_share": subset.is_financial.mean()})
            coverage.append(record)

    measure = []
    units = {"x_text_intensity": (10_000, "keywords per 10,000 Chinese characters"),
             "x_tech_breadth": (1, "categories"), "x_digital_asset_share": (100, "percentage points")}
    for name, values in [("reference_levels", reference), ("adjacent_changes", changes.assign(
            stock_code=panel.stock_code, **{COMPOSITE: panel[CHANGE]}).dropna(subset=[COMPOSITE]))]:
        for field in ([*DIMENSIONS, *scores, COMPOSITE] if name == "reference_levels" else [*scores, COMPOSITE]):
            scale, unit = units.get(field, (1, "index points"))
            value = values[field] * scale
            stats = value.quantile([.05, .25, .5, .75, .95])
            spread = variation(values.assign(**{field: value}), field)
            measure.append({"sample": name, "field": field, "unit": unit, **counts(values),
                            "mean": value.mean(), "sd": value.std(), "p05": stats[.05], "p25": stats[.25],
                            "median": stats[.5], "p75": stats[.75], "p95": stats[.95],
                            "iqr": stats[.75] - stats[.25], "median_absolute": value.abs().median(), **spread})

    asset = panel.loc[valid.iloc[:, :2].all(axis=1) & ~valid.iloc[:, 2]]
    quality = [{"asset_quality": status, **counts(group)} for status, group in asset.groupby("q_digital_asset")]
    correlations = (correlation_rows(reference, [*DIMENSIONS, *scores, COMPOSITE], "reference_levels")
                    + correlation_rows(changes.assign(**{COMPOSITE: panel[CHANGE]}), [*scores, COMPOSITE], "adjacent_changes"))
    return {"composite_measurement": pd.DataFrame(measure), "composite_coverage": pd.DataFrame(coverage),
            "composite_correlations": pd.DataFrame(correlations), "composite_asset_missing": pd.DataFrame(quality)}
