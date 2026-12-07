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


def add_composite(panel):
    """Score on the complete formal panel, before any outcome or control filters."""
    valid = valid_dimensions(panel)
    eligible = panel.year.between(2015, 2023)
    complete = valid.all(axis=1) & eligible
    scores = pd.DataFrame(np.nan, index=panel.index, columns=DIMENSIONS.values())
    for raw, score in DIMENSIONS.items():
        reference = np.sort(panel.loc[complete, raw].to_numpy(dtype=float))
        if reference.size:
            observed = valid[raw] & eligible
            values = panel.loc[observed, raw].to_numpy(dtype=float)
            left = np.searchsorted(reference, values, side="left")
            right = np.searchsorted(reference, values, side="right")
            scores.loc[observed, score] = (left + .5 * (right - left)) * 100 / reference.size
    frame = panel.join(scores).assign(**{COMPOSITE: scores.mean(axis=1, skipna=False)})
    for omitted, field in OMISSIONS.items():
        frame[field] = scores.drop(columns=omitted).mean(axis=1, skipna=False).where(complete)
    frame[LAG] = previous_year(frame, [COMPOSITE])[COMPOSITE]
    frame[CHANGE] = frame[COMPOSITE] - frame[LAG]
    return frame
