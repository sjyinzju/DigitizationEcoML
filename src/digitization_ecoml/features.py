import pandas as pd

from .common import KEY, safe_ratio


def previous_year(frame, columns):
    source = frame.set_index(KEY)[columns]
    keys = pd.MultiIndex.from_arrays([frame.stock_code, frame.year.astype(int) - 1], names=KEY)
    return source.reindex(keys).set_axis(frame.index)


def add_features(frame, recipes):
    inputs = list(dict.fromkeys([value for _, value in recipes.values()]))
    lag = previous_year(frame, inputs)
    output = {}
    for field, (operation, source) in recipes.items():
        current, prior = frame[source], lag[source]
        if operation == "lag":
            output[field] = prior
        elif operation == "difference":
            output[field] = current - prior
        elif operation == "growth":
            output[field] = safe_ratio(current, prior) - 1
        elif operation == "new_adoption":
            known = prior.notna() & current.notna()
            output[field] = (prior.eq(0) & current.eq(1)).astype("Int8").where(known)
        else:
            raise ValueError(f"未识别的年度特征公式 {operation}")
    features = pd.DataFrame(output, index=frame.index)
    features["z_labor_cost_per_employee"] = safe_ratio(
        frame.z_employee_cash_paid, (frame.y_employees + lag.y_employees) / 2,
    )
    features["z_capital_per_employee"] = safe_ratio(frame.z_fixed_assets, frame.y_employees)
    features["x_digital_asset_intensity"] = safe_ratio(frame.x_digital_assets, frame.z_total_assets).where(
        frame.x_digital_assets.le(frame.z_total_assets)
    )
    return features
