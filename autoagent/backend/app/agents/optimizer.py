"""Agent 04 — Optimizer.

Bayesian hyperparameter tuning (Optuna TPE) on the selected model,
cross-validated, then refits the tuned pipeline on the full training
split. Reports the trade-offs it saw across trials.
"""
import numpy as np
import optuna
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from .. import config, tracking
from .base import stage_wrapper, agent_explanation
from .model_selector import candidate_models

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _search_space(trial, name, task):
    rs = config.RANDOM_STATE
    if name == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 500),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            random_state=rs, verbosity=0)
        return (XGBClassifier(eval_metric="logloss", **params) if task == "classification"
                else XGBRegressor(**params))
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 500),
            max_depth=trial.suggest_int("max_depth", 3, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            random_state=rs)
        return (RandomForestClassifier(class_weight="balanced", **params) if task == "classification"
                else RandomForestRegressor(**params))
    if name == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 400),
            max_depth=trial.suggest_int("max_depth", 2, 6),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            random_state=rs)
        return (GradientBoostingClassifier(**params) if task == "classification"
                else GradientBoostingRegressor(**params))
    if name == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=3000, class_weight="balanced",
                                  C=trial.suggest_float("C", 1e-3, 100, log=True))
    if name == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=trial.suggest_float("alpha", 1e-3, 100, log=True))
    raise ValueError(f"No search space for {name}")


@stage_wrapper("optimization", "bayesian hyperparameter optimization tuning")
def run(state, context):
    task, name = state["task_type"], state["best_model_name"]
    pre, X_train, y_train = state["preprocessor"], state["X_train"], state["y_train"]
    scoring = "f1_weighted" if task == "classification" else "r2"
    baseline = next(c for c in state["candidates"] if c["model"] == name)["cv_mean"]

    def objective(trial):
        model = _search_space(trial, name, task)
        pipe = Pipeline([("pre", pre), ("model", model)])
        return float(cross_val_score(pipe, X_train, y_train, cv=3, scoring=scoring, n_jobs=-1).mean())

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE))
    with tracking.run_context(f"hpo-{state['run_id']}", {"stage": "optimization", "model": name}):
        study.optimize(objective, n_trials=config.OPTUNA_TRIALS, show_progress_bar=False)
        tracking.log_params(study.best_params)
        tracking.log_metrics({"best_cv": study.best_value, "baseline_cv": baseline})

    # Keep whichever config actually won: tuned params, or the baseline defaults
    kept_baseline = study.best_value < baseline
    if kept_baseline:
        best_model = candidate_models(task)[name]
    else:
        best_model = _search_space(optuna.trial.FixedTrial(study.best_params), name, task)
    tuned_pipe = Pipeline([("pre", pre), ("model", best_model)]).fit(X_train, y_train)

    trials = [{"trial": t.number, "value": round(float(t.value), 4), "params": t.params}
              for t in study.trials if t.value is not None]
    final_cv = round(float(max(study.best_value, baseline)), 4)
    report = {
        "model": name, "n_trials": len(trials), "sampler": "TPE (Bayesian)",
        "baseline_cv": baseline, "best_trial_cv": round(float(study.best_value), 4),
        "final_cv": final_cv,
        "improvement": round(float(final_cv - baseline), 4),
        "kept_baseline_params": kept_baseline,
        "best_params": ({} if kept_baseline else study.best_params),
        "trial_history": trials,
    }
    fallback = (f"Ran {len(trials)} TPE trials tuning {name}. Baseline CV {scoring} {baseline}, "
                f"best trial {report['best_trial_cv']}. "
                + ("No trial beat the defaults, so baseline hyperparameters were kept."
                   if kept_baseline else f"Adopted tuned params {study.best_params} "
                   f"({report['improvement']:+} improvement)."))
    explanation = agent_explanation(
        "Optimizer", f"Context: {context}\nHPO report: { {k: v for k, v in report.items() if k != 'trial_history'} }",
        fallback)

    return {
        "summary": f"{name}: CV {baseline} -> {report['final_cv']} in {len(trials)} trials"
                   + (" (kept baseline)" if kept_baseline else ""),
        "explanation": explanation,
        "data": report,
        "state_update": {"best_model": tuned_pipe, "hpo_report": report},
    }
