"""Agent 03 — Model Selector.

Trains a bench of candidate models on the preprocessed features, compares
cross-validated metrics, and recommends the best one — with SHAP-based
explainability when available.
"""
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, \
    GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_absolute_error
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from .. import config, tracking
from .base import stage_wrapper, agent_explanation

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def candidate_models(task: str):
    rs = config.RANDOM_STATE
    if task == "classification":
        models = {
            "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "random_forest": RandomForestClassifier(n_estimators=200, random_state=rs, class_weight="balanced"),
            "gradient_boosting": GradientBoostingClassifier(random_state=rs),
        }
        if HAS_XGB:
            models["xgboost"] = XGBClassifier(n_estimators=200, random_state=rs,
                                              eval_metric="logloss", verbosity=0)
    else:
        models = {
            "ridge": Ridge(),
            "random_forest": RandomForestRegressor(n_estimators=200, random_state=rs),
            "gradient_boosting": GradientBoostingRegressor(random_state=rs),
        }
        if HAS_XGB:
            models["xgboost"] = XGBRegressor(n_estimators=200, random_state=rs, verbosity=0)
    return models


@stage_wrapper("model_selection", "model selection comparison metrics {task_type}")
def run(state, context):
    task = state["task_type"]
    pre = state["preprocessor"]
    X_train, y_train = state["X_train"], state["y_train"]
    X_test, y_test = state["X_test"], state["y_test"]
    scoring = "f1_weighted" if task == "classification" else "r2"

    results = []
    with tracking.run_context(f"select-{state['run_id']}", {"stage": "model_selection"}):
        for name, model in candidate_models(task).items():
            pipe = Pipeline([("pre", pre), ("model", model)])
            t0 = time.time()
            cv = cross_val_score(pipe, X_train, y_train, cv=3, scoring=scoring, n_jobs=-1)
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            if task == "classification":
                holdout = {"accuracy": round(float(accuracy_score(y_test, preds)), 4),
                           "f1_weighted": round(float(f1_score(y_test, preds, average="weighted")), 4)}
            else:
                holdout = {"r2": round(float(r2_score(y_test, preds)), 4),
                           "mae": round(float(mean_absolute_error(y_test, preds)), 4)}
            row = {"model": name, "cv_metric": scoring,
                   "cv_mean": round(float(cv.mean()), 4), "cv_std": round(float(cv.std()), 4),
                   "holdout": holdout, "train_seconds": round(time.time() - t0, 2)}
            results.append(row)
            tracking.log_metrics({f"{name}_cv_mean": row["cv_mean"], **{f"{name}_{k}": v for k, v in holdout.items()}})

    results.sort(key=lambda r: r["cv_mean"], reverse=True)
    best = results[0]["model"]

    # SHAP top features (optional, tree models only, sampled for speed)
    top_features = {}
    try:
        import shap
        best_pipe = Pipeline([("pre", pre), ("model", candidate_models(task)[best])]).fit(X_train, y_train)
        Xt = pre.transform(X_train)[:200]
        explainer = shap.TreeExplainer(best_pipe.named_steps["model"])
        sv = explainer.shap_values(Xt)
        vals = np.abs(sv if isinstance(sv, np.ndarray) else sv[0]).mean(axis=0).ravel()
        order = np.argsort(vals)[::-1][:8]
        names = state["feature_names"]
        top_features = {names[i]: round(float(vals[i]), 4) for i in order if i < len(names)}
    except Exception:
        pass  # SHAP is a bonus, never a blocker

    report = {"candidates": results, "selected": best, "selection_metric": scoring,
              "shap_top_features": top_features}
    fallback = (f"Compared {len(results)} models on 3-fold CV ({scoring}). Best: {best} "
                f"with {results[0]['cv_mean']} +/- {results[0]['cv_std']}; "
                f"holdout: {results[0]['holdout']}.")
    explanation = agent_explanation(
        "Model Selection", f"Context: {context}\nComparison table: {results}\nSHAP top features: {top_features}",
        fallback)

    return {
        "summary": f"{best} selected ({scoring}={results[0]['cv_mean']})",
        "explanation": explanation,
        "data": report,
        "state_update": {"candidates": results, "best_model_name": best},
    }
