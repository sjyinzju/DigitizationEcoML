"""Shared firm-year sample construction and clustered estimators."""

from hashlib import blake2b

import numpy as np
import pandas as pd
from scipy.stats import chi2, t
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline

from digitization_ecoml.modeling import company_folds, preprocessor
from digitization_ecoml.composite import COMPOSITE, add_composite


KEY = ["stock_code", "year"]
NUMERIC = ["z_size", "z_roa", "z_leverage", "z_growth", "z_capital_intensity",
           "z_cashflow_ratio", "z_listing_age", "z_top1_share"]
CATEGORICAL = ["z_industry", "z_province"]
CORE = NUMERIC + CATEGORICAL
HISTORY = ["lag1_" + name for name in CORE]
SEED = 42


def prepare(panel, history, config):
    frame = add_composite(panel)
    frame["D"] = frame[COMPOSITE]
    frame["D_text"] = frame.x_text_intensity * 10_000
    frame["E"] = np.log(frame.y_employees.where(frame.y_employees.gt(0)).astype(float))
    fields = config["controls"]["core"]
    historical = history[KEY + fields + ["_annual_public", "q_financial"]].copy()
    historical.loc[historical.q_financial.eq("conflict"), fields] = None
    def join(frame, columns, offset, prefix):
        right = historical[KEY + columns].rename(columns={c: prefix + c for c in columns})
        right["year"] = right.year + offset
        return frame.merge(right, on=KEY, how="left", validate="one_to_one")

    frame = join(frame, ["_annual_public"], 0, "")
    for offset in (1, 2):
        frame = join(frame, fields + ["_annual_public", "q_financial"], offset, f"lag{offset}_")
    return frame


def align(df, columns, offset, prefix):
    right = df[KEY + list(columns)].rename(columns={c: prefix + c for c in columns})
    right["year"] = right.year + offset
    return df.merge(right, on=KEY, how="left", validate="one_to_one")


def complete(df, columns):
    return df.replace({np.inf: np.nan, -np.inf: np.nan}).dropna(subset=list(columns)).reset_index(drop=True)


def difference(df, y, d, controls):
    columns = [y, d, *controls]
    paired = complete(align(df, columns, 1, "prev_"), columns + ["prev_" + c for c in columns])
    for col in (y, d):
        paired[col] = paired[col].astype(float) - paired["prev_" + col].astype(float)
    for col in controls:
        if pd.api.types.is_numeric_dtype(paired[col]):
            paired["delta_" + col] = paired[col].astype(float) - paired["prev_" + col].astype(float)
    return paired


def fingerprint(frame):
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    return blake2b(hashed.tobytes(), digest_size=10).hexdigest()


def sample_info(df):
    counts = df.groupby("stock_code", sort=False).size()
    return dict(n_obs=len(df), n_firms=len(counts), year_min=df.year.min(), year_max=df.year.max(),
                n_singleton=int(counts.eq(1).sum()),
                sample_hash=fingerprint(df[KEY].sort_values(KEY)))


def firm_resamples(firms, draws, seed=SEED):
    """Yield row multiplicities for whole-firm bootstrap draws."""
    codes, unique = pd.factorize(firms, sort=True)
    rng = np.random.default_rng(seed)
    probabilities = np.full(len(unique), 1 / len(unique))
    for counts in rng.multinomial(len(unique), probabilities, size=draws):
        yield counts[codes]


def absorb(values, codes):
    if not codes:
        return values - values.mean(axis=0)
    within = values.copy()
    groups = [np.bincount(c) for c in codes]
    scale = np.maximum(1, np.abs(values).max(axis=0))
    for _ in range(2_000):
        largest = 0
        for group, count in zip(codes, groups):
            sums = np.zeros((len(count), within.shape[1]))
            np.add.at(sums, group, within)
            means = sums / count[:, None]
            within -= means[group]
            largest = max(largest, np.max(np.abs(means) / scale))
        if largest < 1e-11:
            return within
    raise RuntimeError("Fixed effect absorption did not converge")


def _interval(estimate, se, clusters):
    critical = t.ppf(.975, clusters - 1)
    return (float(estimate - critical * se), float(estimate + critical * se),
            float(2 * t.sf(abs(estimate) / se, clusters - 1)) if se > 0 else np.nan)


def _raw_controls(df, controls):
    if not controls:
        return np.empty((len(df), 0))
    return pd.get_dummies(df[list(controls)], drop_first=True, dtype=float).to_numpy(dtype=float)


def linear_model(df, y, d, controls=(), effects=("year",)):
    """OLS after alternating projections, with firm-clustered sandwich covariance."""
    terms = [d] if isinstance(d, str) else list(d)
    df = complete(df[[*dict.fromkeys(KEY + [y, *terms, *controls, *effects])]],
                  [y, *terms, *controls, *effects])
    raw_info = sample_info(df)
    if "stock_code" in effects:
        while len(df):
            repeated = np.logical_and.reduce([df[c].duplicated(keep=False) for c in effects])
            if repeated.all():
                break
            df = df.loc[repeated]
    info = sample_info(df)
    info.update(n_obs_input=raw_info["n_obs"], n_firms_input=raw_info["n_firms"],
                n_singleton=raw_info["n_singleton"])
    out = []
    if info["n_firms"] < 2:
        return [dict(info, term=c, status="insufficient_clusters") for c in terms], None
    codes = [pd.factorize(df[c])[0] for c in effects]
    matrices = np.column_stack((df[[y, *terms]].to_numpy(dtype=float), _raw_controls(df, controls)))
    within = absorb(matrices, codes)
    outcome, x = within[:, 0], within[:, 1:]
    norms = np.linalg.norm(x, axis=0)
    valid = norms > 1e-9 * np.maximum(1, np.linalg.norm(matrices[:, 1:], axis=0))
    z = x[:, valid] / norms[valid]
    gram = z.T @ z
    inv = np.linalg.pinv(gram, hermitian=True, rcond=1e-10)
    coef = inv @ (z.T @ outcome)
    resid = outcome - z @ coef
    cluster = pd.factorize(df.stock_code)[0]
    scores = np.zeros((info["n_firms"], z.shape[1]))
    np.add.at(scores, cluster, z * resid[:, None])
    rank = int(np.trace(inv @ gram).round())
    # Firm effects are nested in clusters. The adjustment counts other effects.
    nonnested = sum(df[c].nunique() - 1 for c in effects if c != "stock_code")
    n, g = len(df), info["n_firms"]
    correction = g / (g - 1) * (n - 1) / max(1, n - rank - nonnested - 1)
    covariance = inv @ (scores.T @ scores) @ inv * correction
    scale = np.outer(norms[valid], norms[valid])
    full_cov = np.full((len(valid), len(valid)), np.nan)
    full_cov[np.ix_(valid, valid)] = covariance / scale
    fitted = np.full(len(valid), np.nan)
    fitted[valid] = coef / norms[valid]
    identified = valid.copy()
    identified[valid] = np.diag(inv @ gram) > 1 - 1e-6
    r2 = 1 - (resid @ resid) / (outcome @ outcome) if outcome @ outcome > 0 else np.nan
    for i, col in enumerate(terms):
        iqr = df[col].quantile(.75) - df[col].quantile(.25)
        row = dict(info, term=col, iqr=float(iqr), r2=float(r2),
                   within_sd=float(np.std(x[:, i])),
                   status="ok" if identified[i] else "no_identified_variation")
        if identified[i]:
            se = np.sqrt(max(0, full_cov[i, i]))
            lo, hi, p = _interval(fitted[i], se, g)
            row.update(estimate=fitted[i], se=se, ci_low=lo, ci_high=hi, p_value=p)
        else:
            row.update(estimate=np.nan, se=np.nan, ci_low=np.nan, ci_high=np.nan, p_value=np.nan)
        out.append(row)
    return out, full_cov[:len(terms), :len(terms)]


def fit_linear(df, y, d, controls=(), effects=("year",)):
    return linear_model(df, y, d, controls, effects)[0]


def wald(rows, covariance, contrast):
    values = np.array([r.get("estimate", np.nan) for r in rows])
    difference = contrast @ values
    variance = contrast @ covariance @ contrast.T
    rank = np.linalg.matrix_rank(variance)
    statistic = float(difference @ np.linalg.pinv(variance) @ difference)
    return statistic, rank, float(chi2.sf(statistic, rank))


def ml_design(df, controls):
    x = df[list(controls)].copy()
    x["year"] = df.year.astype(str)
    for name in x:
        if pd.api.types.is_numeric_dtype(x[name]):
            x[name] = x[name].astype(float)
        else:
            x[name] = x[name].astype(str)
    return x


def learner_pipeline(x, config, learner, *, treatment=None, classification=False, profile=None):
    if learner in {"rf", "random_forest"}:
        # A fixed, bounded forest serves all outcomes and avoids outcome-driven tuning.
        estimator = RandomForestClassifier if classification else RandomForestRegressor
        model = estimator(n_estimators=120, min_samples_leaf=30, max_features=.7,
                          max_depth=13, max_samples=.8, random_state=SEED, n_jobs=2)
        profile = profile or "random_forest"
    else:
        model = (LogisticRegression(solver="liblinear", l1_ratio=1., max_iter=2_000, random_state=SEED)
                 if classification else Lasso(max_iter=2_000, tol=.001))
        profile = profile or "dml"
    return make_pipeline(preprocessor(x, config, profile, treatment=treatment), model)


def metrics(y, prediction):
    return dict(rmse=root_mean_squared_error(y, prediction),
                mae=mean_absolute_error(y, prediction), r2=r2_score(y, prediction))


_treatment_cache = {}


def oof(x, value, keys, folds, learner, config):
    out = np.empty(len(value))
    details = []
    spread = np.std(value)
    for idx, (train, test) in enumerate(folds, 1):
        x_train, x_test = x.iloc[train], x.iloc[test]
        y_train = value[train]
        groups = keys.stock_code.to_numpy()
        pipe = learner_pipeline(x_train, config, learner)
        params = {}
        if learner.lower() == "lasso":
            pipe = GridSearchCV(pipe, {"lasso__alpha": max(np.std(y_train), 1e-8) *
                                        np.array([.0005, .002, .008, .032])},
                                cv=GroupKFold(3), scoring="neg_mean_squared_error", n_jobs=1)
            pipe.fit(x_train, y_train, groups=groups[train])
            params = {"alpha": pipe.best_params_["lasso__alpha"]}
        else:
            pipe.fit(x_train, y_train)
        out[test] = pipe.predict(x_test)
        details.append(dict(fold=idx, train_n=len(train), test_n=len(test),
                            train_firms=len(np.unique(groups[train])), test_firms=len(np.unique(groups[test])),
                            fold_hash=fingerprint(keys.iloc[test][KEY].sort_values(KEY)),
                            **metrics(value[test], out[test]), **params))
    return out, [dict(fold="all", target_sd=spread, **metrics(value, out)), *details]


def fit_dml(df, y, d, controls, learner, config):
    df = complete(df[KEY + list(dict.fromkeys([y, d, *controls]))], [y, d, *controls])
    info = sample_info(df)
    keys = df[KEY]
    folds = list(company_folds(keys, config))
    x = ml_design(df, controls)
    outcome, treatment = df[[y, d]].to_numpy(dtype=float).T
    name = learner.lower()
    parent = x.assign(_firm=keys.stock_code, _treatment=treatment)
    cache_key = (name, tuple(x.columns), fingerprint(parent))
    if cache_key not in _treatment_cache:
        if len(_treatment_cache) >= 32:
            _treatment_cache.pop(next(iter(_treatment_cache)))
        _treatment_cache[cache_key] = oof(x, treatment, keys, folds, name, config)
    dhat, d_details = _treatment_cache[cache_key]
    yhat, y_details = oof(x, outcome, keys, folds, name, config)
    v, u = treatment - dhat, outcome - yhat
    moment = v @ v
    theta = (v @ u) / moment
    score = v * (u - theta * v)
    scores = np.bincount(pd.factorize(keys.stock_code)[0], weights=score)
    g = info["n_firms"]
    se = np.linalg.norm(scores) * np.sqrt(g / (g - 1)) / moment
    lo, hi, p = _interval(theta, se, g)
    row = dict(info, term=d, status="ok", estimate=theta, se=se, ci_low=lo, ci_high=hi,
               p_value=p, r2=r2_score(u, theta * v), residual_variance=np.var(v),
               iqr=float(df[d].quantile(.75) - df[d].quantile(.25)), score_mean=np.mean(score),
               score_sd=np.std(score))
    diagnostics = [dict(part=part, **detail) for part, details in (("Y", y_details), ("D", d_details))
                   for detail in details]
    return row, diagnostics
