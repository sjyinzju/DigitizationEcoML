"""Q4.2. Predict fiscal-year employment from the information known by June 30."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from digitization_ecoml.composite import COMPOSITE, DIMENSIONS, dimension_scores, valid_dimensions
from digitization_ecoml.features import previous_year
from digitization_ecoml.modeling import annual_cutoff, chronological_split

from .common import KEY, firm_resamples, learner_pipeline, metrics, sample_info
from .q3 import DIRECTIONS, ORANGE, TEAL, TECHNOLOGY, save_plot


TOTAL, PRODUCTION, BACHELOR = "y_employees", "y_production", "y_bachelor_plus"
COUNTS = [TOTAL, PRODUCTION, BACHELOR, "y_technical", "y_sales"]
SHARES = [f"{name}_share" for name in COUNTS[1:]]
DIGITAL = [*DIMENSIONS, "q_digital_asset", *TECHNOLOGY, *DIRECTIONS]
FINANCIAL_DATES = {
    "z_size": ["_balancesheet_public"],
    "z_roa": ["_balancesheet_public", "_income_public"],
    "z_leverage": ["_balancesheet_public"],
    "z_growth": ["_income_public"],
    "z_capital_intensity": ["_balancesheet_public"],
    "z_cashflow_ratio": ["_balancesheet_public", "_cashflow_public"],
    "z_top1_share": ["_top1_public"],
    "z_rd_investment_intensity": ["_rd_public", "_income_public"],
}
BLOCKS = {
    "M0": [],
    "M1": [COMPOSITE],
    "M2": list(DIMENSIONS.values()),
    "M3": ["x_asset_score", *TECHNOLOGY, *DIRECTIONS],
}
PREDICTION_FILE = "q42_test_predictions.parquet"


@dataclass(frozen=True)
class Task:
    label: str
    field: str
    kind: str
    unit: str


TASKS = {
    "total_risk": Task("总就业收缩", TOTAL, "risk", "概率"),
    "production_risk": Task("生产人数收缩", PRODUCTION, "risk", "概率"),
    "total_loss": Task("总就业净减员", TOTAL, "loss", "人"),
    "production_loss": Task("生产人员净减员", PRODUCTION, "loss", "人"),
    "production_share": Task("生产份额变化", "y_production_share", "share", "百分点"),
    "bachelor_change": Task("本科及以上人数变化", BACHELOR, "log_change", "对数变化×100"),
    "technical_change": Task("技术人数变化", "y_technical", "log_change", "对数变化×100"),
    "sales_change": Task("销售人数变化", "y_sales", "log_change", "对数变化×100"),
}


def employment_values(employment):
    """Keep verified category values and real zeros from the processed source."""
    frame = employment[[*KEY, *(field for field in COUNTS if field != BACHELOR), *SHARES]].copy()
    frame[BACHELOR] = employment[["y_bachelor", "y_postgraduate"]].sum(axis=1, min_count=2)
    education = [BACHELOR, f"{BACHELOR}_share"]
    occupation = [f for f in [*COUNTS[1:], *SHARES] if f not in education]
    for columns, quality in ((education, "q_education"), (occupation, "q_occupation")):
        frame[columns] = frame[columns].where(employment[quality].ne("conflict").fillna(False), axis=0)
    frame[COUNTS] = frame[COUNTS].astype(float)
    frame[SHARES] = frame[SHARES].astype(float)
    return frame


def forecast_sample(history, employment, panel_keys, config):
    """Separate the prior-year scoring population from subsequently observed labels."""
    cfg = config["q4_forecast"]
    history = history.merge(employment, on=KEY, how="left", validate="one_to_one")
    prior = history.loc[history.year.add(1).between(cfg["first_target_year"], cfg["last_target_year"])].copy()
    lag = previous_year(history, [*COUNTS, *SHARES, "_annual_public"]).loc[prior.index]
    sample = prior[KEY].assign(year=prior.year + 1)
    cutoff = annual_cutoff(sample.year, cfg["month_day"])
    sample["left_before_forecast"] = prior.delist_date.le(cutoff)
    sample["published"] = prior._annual_public.le(cutoff)
    sample["feature_public"] = prior._annual_public
    sample["eligible"] = ~sample.left_before_forecast & sample.published

    features = prior[[*config["controls"]["core"], "z_rd_investment_intensity"]].copy()
    for field, dates in FINANCIAL_DATES.items():
        available = prior[dates].le(cutoff, axis=0).all(axis=1) & prior.q_financial.ne("conflict")
        features[field] = prior[field].where(available)
    for field in config["controls"]["categorical"]:
        if field in features:
            features[field] = features[field].astype(object).where(features[field].notna(), np.nan)
    lag_available = lag._annual_public.le(cutoff)
    start_log = np.log1p(prior[COUNTS])
    lag_log = np.log1p(lag[COUNTS]).where(lag_available, axis=0)
    start_log[TOTAL] = np.log(prior[TOTAL])
    lag_log[TOTAL] = np.log(lag[TOTAL]).where(lag_available)
    growth = start_log - lag_log
    features = pd.concat([features, start_log.add_prefix("log_"), growth.add_suffix("_change"), prior[SHARES],
                          (100 * (prior[SHARES] - lag[SHARES].where(lag_available, axis=0)))
                          .add_suffix("_change")], axis=1)

    label = sample[KEY].merge(employment, on=KEY, how="left", validate="one_to_one").set_axis(sample.index)
    publication = history.set_index(KEY)._annual_public
    origin_keys = pd.MultiIndex.from_frame(sample[KEY])
    sample["label_public"] = publication.reindex(origin_keys).to_numpy()
    sample["in_formal_panel"] = origin_keys.isin(pd.MultiIndex.from_frame(panel_keys))
    for task_id, task in TASKS.items():
        start, end = prior[task.field], label[task.field]
        sample[f"available_{task_id}"] = sample.eligible & start.notna()
        if task.kind == "risk":
            value = end.lt(start).astype(float).where(end.notna() & start.notna())
        elif task.kind == "loss":
            value = (start - end).clip(lower=0)
        elif task.kind == "share":
            value = 100 * (end - start)
        else:
            value = 100 * (np.log1p(end) - np.log1p(start))
        sample[task_id] = value
    for field in (TOTAL, PRODUCTION):
        sample[f"prior_{field}"] = prior[field]
        sample[f"growth_{field}"] = growth[field]
    return sample.reset_index(drop=True), features.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)


def information_sets(sample, base, digital, history, config, train_through, fit_date):
    """Fit a single vintage of the digital scale and align current and earlier information."""
    cfg = config["q4_forecast"]
    source = digital.merge(history[[*KEY, "_annual_public"]], on=KEY, how="inner", validate="one_to_one")
    reference = source.loc[source.year.between(cfg["first_target_year"] - 2, train_through - 1) &
                           source._annual_public.le(fit_date)]
    scores = dimension_scores(source, reference)
    scores[COMPOSITE] = scores[list(DIMENSIONS.values())].mean(axis=1, skipna=False)
    detail = source[[*TECHNOLOGY, *DIRECTIONS]].astype(float)
    detail[DIRECTIONS] *= 10_000
    names = list(dict.fromkeys(field for block in BLOCKS.values() for field in block))
    levels = pd.concat([source[[*KEY, "_annual_public"]], scores, detail], axis=1)
    lag = previous_year(levels, [*names, "_annual_public"])
    cutoff = annual_cutoff(levels.year + 1, cfg["month_day"])
    current = levels[names].where(levels._annual_public.le(cutoff), axis=0)
    change = current - lag[names].where(lag._annual_public.le(cutoff), axis=0)
    features = pd.concat([levels[KEY].assign(year=levels.year + 1), current, change.add_suffix("_change")], axis=1)
    features = sample[KEY].merge(features, on=KEY, how="left", validate="one_to_one").drop(columns=KEY)
    blocks = {name: pd.concat([base, features[[*fields, *(f"{f}_change" for f in fields)]]], axis=1)
              for name, fields in BLOCKS.items()}
    used = reference.loc[valid_dimensions(reference).all(axis=1)]
    reference_counts = used.groupby("year").stock_code.agg(n_obs="size", n_firms="nunique").reset_index()
    return blocks, reference_counts.assign(train_through=train_through, fit_date=fit_date)


def train_predict(blocks, outcome, train, score, task, config):
    classification = task.kind == "risk"
    settings = config["q4_forecast"]
    y = outcome.iloc[train].to_numpy()
    prediction = {("historical_rate" if classification else "zero_change", "benchmark"):
                  np.full(len(score), y.mean() if classification else 0.)}
    for block, features in blocks.items():
        x = features.iloc[train]
        future = features.iloc[score]
        for learner in ("logistic" if classification else "lasso", "rf"):
            model = learner_pipeline(x, config, learner, classification=classification,
                                     profile=None if learner == "rf" else "lasso")
            if learner == "logistic":
                model.set_params(logisticregression__C=settings["logistic_c"])
            elif learner == "lasso":
                model.set_params(lasso__alpha=settings["lasso_alpha_sd"] * max(y.std(), 1e-8))
            model.fit(x, y)
            values = model.predict_proba(future)[:, 1] if classification else model.predict(future)
            prediction[learner, block] = np.maximum(values, 0) if task.kind == "loss" else values
    return prediction


def evaluate(y, prediction, classification):
    if classification:
        return dict(ap=average_precision_score(y, prediction), roc_auc=roc_auc_score(y, prediction),
                    brier=brier_score_loss(y, prediction), event_rate=y.mean(), predicted_mean=prediction.mean())
    result = metrics(y, prediction)
    zero_mse = np.square(y).mean()
    return dict(result, r2_vs_zero=1 - result["rmse"] ** 2 / zero_mse if zero_mse else np.nan,
                actual_mean=y.mean(), actual_median=np.median(y), actual_p90=np.quantile(y, .9),
                predicted_mean=prediction.mean(), predicted_median=np.median(prediction))


def evaluations(sample, y, prediction, selected, task_id, task, split):
    meta = dict(task=task_id, unit=task.unit, split=split, **sample_info(sample))
    return [dict(meta, learner=key[0], block=key[1], frozen_choice=key == selected,
                 **evaluate(y, values, task.kind == "risk")) for key, values in prediction.items()]


def incremental(sample, y, predictions, task_id, classification, split, draws):
    keys = [key for key in predictions if key[1] != "benchmark"]
    if classification:
        def performance(weights=None):
            return {key: average_precision_score(y, predictions[key], sample_weight=weights) for key in keys}
    else:
        loss = {key: np.square(y - predictions[key]) for key in keys}

        def performance(weights=None):
            return {key: -np.sqrt(np.average(loss[key], weights=weights)) for key in keys}
    change = [key for key in keys if key[1] != "M0"]
    point = performance()
    bootstrap = []
    for counts in firm_resamples(sample.stock_code, draws):
        values = performance(counts)
        bootstrap.append([values[key] - values[key[0], "M0"] for key in change])
    intervals = np.quantile(bootstrap, [.025, .975], axis=0).T
    meta = dict(task=task_id, split=split, metric="AP" if classification else "RMSE", **sample_info(sample))
    return [dict(meta, learner=key[0], block=key[1], baseline=abs(point[key[0], "M0"]),
                 candidate=abs(point[key]), improvement=point[key] - point[key[0], "M0"],
                 ci_low=bounds[0], ci_high=bounds[1]) for key, bounds in zip(change, intervals)]


def calibration(sample, y, prediction, task):
    frame = sample[KEY].assign(observed=y, probability=prediction)
    edges = [*np.linspace(0, .8, 9), 1.]
    labels = [f"{left:.0%}–{right:.0%}" for left, right in zip(edges, edges[1:])]
    frame["probability_bin"] = pd.cut(frame.probability, bins=edges, labels=labels, include_lowest=True)
    return (frame.groupby("probability_bin", observed=True).agg(
        n_obs=("observed", "size"), n_firms=("stock_code", "nunique"),
        observed_rate=("observed", "mean"), mean_probability=("probability", "mean"))
        .reset_index().assign(task=task))


def coverage(sample, task, masks, final_blocks, seen):
    rows = []
    for year, part in sample.groupby("year"):
        known = part[f"available_{task}"]
        observed = known & part[task].notna()
        rows.append(dict(task=task, year=year, candidates=len(part), already_delisted=part.left_before_forecast.sum(),
                         prior_report_unavailable=(~part.left_before_forecast & ~part.published).sum(),
                         prior_target_unavailable=(part.eligible & ~known).sum(), scoreable=known.sum(),
                         verified=observed.sum(), unverifiable=(known & ~observed).sum(),
                         verified_outside_panel=(observed & ~part.in_formal_panel).sum(),
                         scoreable_with_full_D=(known & final_blocks["M1"].loc[part.index, COMPOSITE].notna()).sum(),
                         scoreable_unseen=(known & ~part.stock_code.isin(seen)).sum(),
                         verified_unseen=(observed & ~part.stock_code.isin(seen)).sum(),
                         **{name: int(part.index.isin(indices).sum()) for name, indices in masks.items()}))
    return rows


def plot(metrics_table, increment, calibrations, figures):
    scored = metrics_table.loc[metrics_table.split.eq("test") & metrics_table.frozen_choice]
    baseline = metrics_table.loc[metrics_table.split.eq("test") & metrics_table.block.eq("benchmark")].set_index("task")
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 4.2), layout="constrained", sharex=True, sharey=True)
    for ax, (task, data) in zip(axes, calibrations.groupby("task", sort=False)):
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color=".55")
        ax.scatter(data.mean_probability, data.observed_rate, s=12 + .06 * data.n_obs, color=TEAL, alpha=.73)
        row = scored.loc[scored.task.eq(task)].iloc[0]
        ax.set(xlim=(0, 1), ylim=(0, 1), title=f"{TASKS[task].label} · AP {row.ap:.3f}",
               xlabel="平均预测概率")
        ax.grid(alpha=.18)
    axes[0].set_ylabel("实际净减少比例")
    fig.suptitle("2022—2023 年就业预警概率校准 · 圆点大小对应样本量")
    save_plot(fig, figures / "q4_2_calibration")

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained", sharey=True)
    data = increment.loc[increment.split.eq("test")].copy()
    data["relative"] = 100 * data.improvement / data.baseline
    limit = max(1., data.relative.abs().max())
    for ax, linear in zip(axes, (True, False)):
        part = data.loc[data.learner.ne("rf") if linear else data.learner.eq("rf")]
        matrix = part.pivot(index="task", columns="block", values="relative").reindex(TASKS)
        ax.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        for row, values in enumerate(matrix.to_numpy()):
            for col, value in enumerate(values):
                caption = f"{value:+.2f}%" if round(value, 2) else "0.00%"
                ax.text(col, row, caption, ha="center", va="center",
                        color="white" if abs(value) > .60 * limit else "#182735")
        ax.set_xticks(range(len(matrix.columns)), matrix.columns)
        ax.set_yticks(range(len(TASKS)), [task.label for task in TASKS.values()])
        ax.set_title("L1 Logistic / LASSO" if linear else "随机森林")
    fig.suptitle("相对 M0 的时间外预测增益 · AP 提升率或 RMSE 降幅")
    save_plot(fig, figures / "q4_2_increment")

    continuous = scored.loc[scored.rmse.notna()].copy()
    continuous["baseline_rmse"] = continuous.task.map(baseline.rmse)
    relative = 100 * (1 - continuous.rmse / continuous.baseline_rmse)
    fig, ax = plt.subplots(figsize=(8.1, 4), layout="constrained")
    y = np.arange(len(continuous))
    ax.barh(y, relative, color=np.where(relative.ge(0), TEAL, ORANGE), alpha=.9)
    ax.axvline(0, color=".5", lw=1)
    ax.set(yticks=y, yticklabels=[TASKS[key].label for key in continuous.task],
           xlabel="冻结模型相对零变化基准的 RMSE 降幅（%）", title="2022—2023 年人员净变化预测")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.18)
    save_plot(fig, figures / "q4_2_forecast")


def run(data, panel, history, config, tables, figures, local):
    employment = employment_values(pd.read_parquet(data / "processed/employment.parquet"))
    digital = pd.read_parquet(data / "processed/digital.parquet", columns=[*KEY, *DIGITAL])
    sample, base = forecast_sample(history, employment, panel[KEY], config)
    train, valid, test = chronological_split(sample, config)
    validation_year = config["validation_split"]["validation_through"]
    month_day = config["q4_forecast"]["month_day"]
    validate_on, freeze_on = (pd.to_datetime(f"{year}{month_day}", format="%Y%m%d")
                              for year in (validation_year, validation_year + 1))
    early, early_reference = information_sets(sample, base, digital, history, config,
                                             config["validation_split"]["train_through"], validate_on)
    final, final_reference = information_sets(sample, base, digital, history, config, validation_year, freeze_on)
    pd.concat([early_reference, final_reference]).to_csv(tables / "q4_2_reference.csv", index=False)
    draws = config["q4_forecast"]["bootstrap_draws"]
    sample_rows, metric_rows, choices, increments, calibrations, test_predictions = [], [], [], [], [], []
    for task_id, task in TASKS.items():
        scored = sample[f"available_{task_id}"].to_numpy()
        observed = sample[task_id].notna().to_numpy() & scored
        known_early = observed & sample.label_public.le(validate_on).to_numpy()
        known_final = observed & sample.label_public.le(freeze_on).to_numpy()
        in_train = train[known_early[train]]
        in_valid = valid[known_final[valid]]
        final_candidates = np.r_[train, valid]
        training = final_candidates[known_final[final_candidates]]
        score = test[scored[test]]
        seen = sample.iloc[training].stock_code.unique()
        sample_rows.extend(coverage(sample, task_id, dict(validation_training=in_train,
                                                         selection_evaluation=in_valid, final_training=training),
                                    final, seen))
        print(f"Q4.2 {task_id} · training {len(in_train):,}/{len(training):,}, "
              f"validation {len(in_valid):,}, test scoring {len(score):,}", flush=True)
        y_valid = sample[task_id].iloc[in_valid].to_numpy()
        validation = train_predict(early, sample[task_id], in_train, in_valid, task, config)
        performance = {key: (average_precision_score(y_valid, values) if task.kind == "risk"
                             else -np.sqrt(np.mean(np.square(y_valid - values))))
                       for key, values in validation.items() if key[1] != "benchmark"}
        selected = max(performance, key=performance.get)
        best_m0 = max((key for key in performance if key[1] == "M0"), key=performance.get)
        choices.append(dict(task=task_id, learner=selected[0], block=selected[1], freeze_on=freeze_on,
                            primary_metric="AP" if task.kind == "risk" else "RMSE",
                            validation_metric=abs(performance[selected]), best_m0_learner=best_m0[0],
                            best_m0_validation_metric=abs(performance[best_m0]),
                            validation_improvement=performance[selected] - performance[best_m0]))
        metric_rows.extend(evaluations(sample.iloc[in_valid], y_valid, validation, selected, task_id, task, "validation"))
        predictions = train_predict(final, sample[task_id], training, score, task, config)
        future = sample.iloc[score]
        result = future[KEY].assign(task=task_id, prediction=predictions[selected], observed=future[task_id],
                                    label_public=future.label_public)
        if task.kind == "risk":
            result = result.assign(size=future[f"prior_{TOTAL}"], prior_count=future[f"prior_{task.field}"],
                                   historical_growth=future[f"growth_{task.field}"],
                                   initial_digital=final["M1"].loc[future.index, COMPOSITE])
        test_predictions.append(result)
        verified = future[task_id].notna().to_numpy()
        subsets = {"test": verified, **{str(year): verified & future.year.eq(year).to_numpy()
                                       for year in sorted(future.year.unique())}}
        for split, mask in subsets.items():
            part = future.loc[mask]
            y = part[task_id].to_numpy()
            paired = {key: values[mask] for key, values in predictions.items()}
            metric_rows.extend(evaluations(part, y, paired, selected, task_id, task, split))
            increments.extend(incremental(part, y, paired, task_id, task.kind == "risk", split, draws))
            if split == "test" and task.kind == "risk":
                calibrations.append(calibration(part, y, paired[selected], task_id))
        for name, seen_mask in (("previously_seen", future.stock_code.isin(seen)),
                                ("unseen", ~future.stock_code.isin(seen))):
            mask = verified & seen_mask.to_numpy()
            part = future.loc[mask]
            metric_rows.extend(evaluations(part, part[task_id].to_numpy(), {selected: predictions[selected][mask]},
                                           selected, task_id, task, name))
    metric_table, increment = pd.DataFrame(metric_rows), pd.DataFrame(increments)
    calibration_table = pd.concat(calibrations, ignore_index=True)
    pd.DataFrame(sample_rows).to_csv(tables / "q4_2_samples.csv", index=False)
    pd.DataFrame(choices).to_csv(tables / "q4_2_selected.csv", index=False)
    metric_table.to_csv(tables / "q4_2_metrics.csv", index=False)
    increment.to_csv(tables / "q4_2_increment.csv", index=False)
    calibration_table.to_csv(tables / "q4_2_calibration.csv", index=False)
    pd.concat(test_predictions, ignore_index=True).to_parquet(local / PREDICTION_FILE, index=False)
    plot(metric_table, increment, calibration_table, figures)
