"""Fixed-reference measurement for the 2015–2023 research panel."""

import numpy as np
import pandas as pd

from .features import previous_year


DIMENSIONS = {"x_text_intensity": "x_text_score", "x_tech_breadth": "x_tech_score",
              "x_digital_asset_share": "x_asset_score"}
COMPOSITE = "x_digital_composite"
CHANGE = f"{COMPOSITE}_change"
LAG = f"{COMPOSITE}_lag1"
OMISSIONS = dict(zip(DIMENSIONS.values(),
                     ("x_digital_no_text", "x_digital_no_tech", "x_digital_no_asset")))


def valid_dimensions(panel):
    text, tech, asset = (panel[field].astype(float) for field in DIMENSIONS)
    return pd.DataFrame({
        "x_text_intensity": np.isfinite(text) & text.ge(0),
        "x_tech_breadth": tech.isin(range(7)),
        "x_digital_asset_share": asset.between(0, 1) & panel.q_digital_asset.isin(["ok", "recalculated"]),
    })


def dimension_scores(panel, reference):
    """Map valid dimensions to a common complete-case reference by midrank."""
    valid = valid_dimensions(panel)
    complete = reference.loc[valid_dimensions(reference).all(axis=1)]
    scores = pd.DataFrame(np.nan, index=panel.index, columns=DIMENSIONS.values())
    for raw, score in DIMENSIONS.items():
        ranked = np.sort(complete[raw].to_numpy(dtype=float))
        if ranked.size:
            observed = valid[raw]
            values = panel.loc[observed, raw].to_numpy(dtype=float)
            left = np.searchsorted(ranked, values, side="left")
            right = np.searchsorted(ranked, values, side="right")
            scores.loc[observed, score] = (left + .5 * (right - left)) * 100 / ranked.size
    return scores


def add_composite(panel):
    """Score on the complete formal panel, before any outcome or control filters."""
    eligible = panel.year.between(2015, 2023)
    scores = dimension_scores(panel, panel.loc[eligible]).where(eligible, axis=0)
    complete = scores.notna().all(axis=1)
    frame = panel.join(scores).assign(**{COMPOSITE: scores.mean(axis=1, skipna=False)})
    for omitted, field in OMISSIONS.items():
        frame[field] = scores.drop(columns=omitted).mean(axis=1, skipna=False).where(complete)
    frame[LAG] = previous_year(frame, [COMPOSITE])[COMPOSITE]
    frame[CHANGE] = frame[COMPOSITE] - frame[LAG]
    return frame
