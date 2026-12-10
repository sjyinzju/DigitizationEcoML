from dataclasses import dataclass

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from .common import KEY, ROOT


@dataclass
class Design:
    keys: pd.DataFrame
    outcome: pd.Series
    treatment: pd.Series
    controls: pd.DataFrame

    def features(self):
        return pd.concat([self.treatment, self.controls], axis=1)


class TrainingQuantileClip(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    def __init__(self, limits=(.01, .99)):
        self.limits = limits

    def fit(self, x, y=None):
        frame = pd.DataFrame(x)
        self.n_features_in_ = frame.shape[1]
        self.bounds_ = frame.quantile(self.limits).to_numpy()
        return self

    def transform(self, x):
        bottom, top = self.bounds_
        lower = np.where(np.isnan(bottom), -np.inf, bottom)
        upper = np.where(np.isnan(top), np.inf, top)
        return np.clip(np.asarray(x, dtype=float), lower, upper)


def modeling_config(root=ROOT):
    with (root / "Data/config/modeling.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def modeling_inputs(data):
    panel = pd.read_parquet(data / "final/firm_year_panel.parquet")
    history = pd.read_parquet(data / "processed/controls.parquet")
    length = pd.read_parquet(data / "processed/digital.parquet", columns=[*KEY, "z_report_chars"])
    return panel, history.merge(length, on=KEY, how="left", validate="one_to_one")


def relevant_quality(outcome, measure):
    result = []
    if any(x in outcome for x in ("bachelor", "postgraduate", "college", "highschool", "edu_other")):
        result.append("q_education")
    if any(x in outcome for x in ("production", "technical", "sales", "finance", "job_other")):
        result.append("q_occupation")
    if measure.startswith("asset"):
        result.append("q_digital_asset")
    return result


def annual_cutoff(year, month_day="1231"):
    return pd.to_datetime(year.astype(str) + month_day, format="%Y%m%d")


def build_design(panel, history, config, *, outcome, measure, relation, purpose, estimator,
                 include_core=True, extra_controls=(), omit_controls=(), filters=None):
    valid_y = {name for names in config["outcomes"].values() for name in names}
    if outcome not in valid_y:
        raise ValueError(f"结果字段不在研究配置中 {outcome}")
    if relation == "change" and outcome not in config["outcomes"]["dynamic"]:
        raise ValueError("动态关系要求指定变化结果变量")
    choices = config["digitization"].get(measure, {})
    design = config["designs"][purpose]
    if relation not in choices or relation not in design["control_year_offsets"]:
        raise ValueError("这个数字化口径、时序与研究用途的组合未定义")
    profile = config["preprocessing"]["profiles"][estimator]
    if estimator in {"pds", "dml", "causal_forest"} and purpose != "causal":
        raise ValueError("PDS、DML 和因果森林配置使用预处理协变量的因果样本")
    treatment = choices[relation]
    offset = design["control_year_offsets"][relation]
    specification = config["controls"]
    core = specification["core"] if include_core else []
    omitted = set(omit_controls) | set(profile.get("omit_controls", []))
    features = [x for x in dict.fromkeys([*core, *extra_controls]) if x not in omitted]
    extra = set(extra_controls)
    lag_y = extra.intersection(specification["past_outcomes"])
    mechanisms = extra.intersection(specification["mechanisms"])
    forbidden = set(config["restrictions"]["goal_or_future"]) | set(config["restrictions"]["uses_current_employment"])
    if any(x in forbidden or (x.startswith("y_") and x not in lag_y) for x in features):
        raise ValueError("所选协变量包含标识、未来信息或当期就业结果成分")
    if lag_y and purpose != "prediction":
        raise ValueError("就业滞后值只用于明确的年度预测配置")
    if mechanisms and purpose != "mechanism":
        raise ValueError("潜在中介变量须通过机制研究配置单独调用")
    if purpose in {"causal", "prediction"} and extra.intersection(config["restrictions"]["pre_treatment_exclusions"]):
        raise ValueError("年报长度属于同期披露信息")
    available = set(history if offset else panel) | lag_y
    if invalid := set(features).difference(available):
        raise ValueError(f"当前时序缺少协变量 {sorted(invalid)}")

    graph = config["restrictions"]["deterministic_inputs"]
    selected = set(features)
    if any(derived in selected and set(inputs).issubset(selected) for derived, inputs in graph.items()):
        raise ValueError("协变量组包含确定性重复表达")
    treatment_base = config["digitization"][measure].get("same_year", treatment)
    treatment_offsets = {"same_year": {0}, "lagged": {1}, "change": {0, 1}}[relation]
    if offset in treatment_offsets and selected.intersection(graph.get(treatment_base, [])):
        raise ValueError("协变量组包含当期处理变量的确定性组成字段")

    quality = relevant_quality(outcome, measure)
    switches = {**config["sample"], **(filters or {})}
    eligible = panel[outcome].notna() & panel[treatment].notna()
    if switches["exclude_financial"]:
        eligible &= panel.is_financial.eq(False)
    if switches["exclude_st"]:
        eligible &= panel.is_st.eq(False)
    for field in quality:
        status = panel[field]
        if switches["exclude_conflicts"]:
            eligible &= status.ne("conflict")
        if switches["exclude_recovered_employment"] and field != "q_digital_asset":
            eligible &= status.ne("recovered")
    sample = panel.loc[eligible].reset_index(drop=True)
    prior_controls = [field for field in features if field not in lag_y]
    date_required = design.get("require_report_published", False)
    quality_required = switches["exclude_conflicts"] and any(field.startswith("z_") for field in features)
    metadata = ["_annual_public"] if date_required else []
    if quality_required:
        metadata.append("q_financial")
    announcements = {field: column for field, column in specification["mechanism_disclosures"].items()
                     if field in features and offset}
    metadata.extend(dict.fromkeys(announcements.values()))
    if offset and (prior_controls or metadata):
        historical = history[[*KEY, *prior_controls, *metadata]].copy()
        historical["year"] += offset
        joined = sample[KEY].merge(historical, on=KEY, how="left", validate="one_to_one")
        frame = pd.concat([joined[prior_controls], sample[list(lag_y)]], axis=1)[features]
    else:
        joined = sample
        frame = sample[features].copy()
    accepted = pd.Series(True, index=sample.index)
    if date_required:
        cutoff = annual_cutoff(sample.year)
        accepted &= joined._annual_public.le(cutoff)
    if announcements:
        cutoff = annual_cutoff(sample.year)
        for field, column in announcements.items():
            frame[field] = frame[field].where(joined[column].le(cutoff))
    if quality_required:
        accepted &= joined.q_financial.ne("conflict")
    if profile["missing"] == "complete":
        accepted &= frame.notna().all(axis=1)
    sample, frame = sample.loc[accepted], frame.loc[accepted].copy()
    for field in set(specification["categorical"]).intersection(frame):
        values = frame[field].astype("string").astype(object)
        frame[field] = values.where(values.notna(), np.nan)
    return Design(
        sample[KEY].reset_index(drop=True), sample[outcome].reset_index(drop=True),
        sample[treatment].reset_index(drop=True), frame.reset_index(drop=True),
    )


def preprocessor(features, config, estimator, treatment=None):
    settings = config["preprocessing"]
    profile = settings["profiles"][estimator]
    numerics = features.select_dtypes(include="number").columns.tolist()
    categories = features.columns.difference(numerics, sort=False).tolist()
    clip = [c for c in settings["winsor"]["columns"] if c in numerics and c != treatment and profile["winsorize"]]
    remaining = [c for c in numerics if c not in clip]
    scaler = {"none": None, "standard": StandardScaler, "robust": RobustScaler}[profile["scale"]]
    transforms = []
    for name, columns in (("clipped", clip), ("numeric", remaining)):
        if not columns:
            continue
        steps = []
        if name == "clipped":
            steps.append(("clip", TrainingQuantileClip(tuple(settings["winsor"]["limits"]))))
        if profile["missing"] == "median_indicator":
            steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True)))
        if scaler:
            steps.append(("scale", scaler()))
        transforms.append((name, Pipeline(steps) if steps else "passthrough", columns))
    if categories:
        drop = "first" if estimator in {"ols", "fixed_effects", "pds"} else None
        encoder = Pipeline([
            ("missing", SimpleImputer(strategy="constant", fill_value="未披露")),
            ("encode", OneHotEncoder(handle_unknown="ignore", drop=drop)),
        ])
        transforms.append(("categorical", encoder, categories))
    return ColumnTransformer(transforms)


def chronological_split(keys, config):
    cfg = config["validation_split"]
    first, second = cfg["train_through"], cfg["validation_through"]
    year = keys.year
    return (
        np.flatnonzero(year.le(first)),
        np.flatnonzero(year.gt(first) & year.le(second)),
        np.flatnonzero(year.gt(second)),
    )


def forward_folds(keys, config):
    cfg = config["validation_split"]
    observed = sorted(keys.year.unique())
    for year in observed[cfg["forward_min_train_years"]:]:
        prior = keys.year.lt(year - cfg["forward_gap_years"])
        if keys.loc[prior, "year"].nunique() >= cfg["forward_min_train_years"]:
            yield np.flatnonzero(prior), np.flatnonzero(keys.year.eq(year))


def company_folds(keys, config):
    count = config["validation_split"]["retrospective_group_folds"]
    return GroupKFold(n_splits=count).split(keys, groups=keys.stock_code)


def modeling_smoke(data, config):
    panel, history = modeling_inputs(data)
    design = build_design(
        panel, history, config, outcome="y_technical_share", measure="text", relation="lagged",
        purpose="prediction", estimator="lasso",
    )
    train, valid, test = chronological_split(design.keys, config)
    x = design.features()
    graph = preprocessor(x, config, "lasso", treatment=design.treatment.name)
    transformed = graph.fit_transform(x.iloc[train])
    graph.transform(x.iloc[valid])
    graph.transform(x.iloc[test])
    causal = build_design(
        panel, history, config, outcome="y_bachelor_plus_share", measure="text", relation="same_year",
        purpose="causal", estimator="dml",
    )
    folds = list(company_folds(causal.keys, config))
    for in_fold, out_fold in folds:
        assert not set(causal.keys.iloc[in_fold].stock_code).intersection(causal.keys.iloc[out_fold].stock_code)
    in_fold, out_fold = folds[0]
    fit_only = preprocessor(causal.controls, config, "dml")
    fit_only.fit(causal.controls.iloc[in_fold]).transform(causal.controls.iloc[out_fold])
    return {
        "train": len(train), "validation": len(valid), "test": len(test), "encoded_features": transformed.shape[1],
        "company_folds": len(folds), "dml_rows": len(causal.outcome),
        "forward_folds": len(list(forward_folds(design.keys, config))),
    }
