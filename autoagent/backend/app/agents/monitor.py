"""Agent 06 — Monitor.

Baseline drift monitoring: computes Population Stability Index (PSI)
between the training distribution and the holdout (a stand-in for live
traffic), plus prediction-distribution stats. Flags features above the
0.2 PSI retraining threshold and records a lesson into the RAG store.
"""
import numpy as np
import pandas as pd
from .. import knowledge
from .base import stage_wrapper, agent_explanation

PSI_WARN, PSI_ALERT = 0.1, 0.2


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    expected, actual = expected.dropna(), actual.dropna()
    if expected.empty or actual.empty:
        return 0.0
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    e_pct = np.clip(np.histogram(expected, bins=edges)[0] / len(expected), 1e-4, None)
    a_pct = np.clip(np.histogram(actual, bins=edges)[0] / len(actual), 1e-4, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


@stage_wrapper("monitoring", "model monitoring drift detection retraining triggers")
def run(state, context):
    X_train, X_test = state["X_train"], state["X_test"]
    pipe, task = state["best_model"], state["task_type"]

    feature_psi = {}
    for c in X_train.select_dtypes(include=np.number).columns[:30]:
        feature_psi[c] = round(psi(X_train[c], X_test[c]), 4)
    alerts = {c: v for c, v in feature_psi.items() if v >= PSI_ALERT}
    warnings = {c: v for c, v in feature_psi.items() if PSI_WARN <= v < PSI_ALERT}

    preds = pipe.predict(X_test)
    if task == "classification":
        vals, counts = np.unique(preds, return_counts=True)
        pred_dist = {str(int(v)): int(c) for v, c in zip(vals, counts)}
    else:
        pred_dist = {"mean": round(float(np.mean(preds)), 4), "std": round(float(np.std(preds)), 4),
                     "p05": round(float(np.quantile(preds, 0.05)), 4),
                     "p95": round(float(np.quantile(preds, 0.95)), 4)}

    retrain = bool(alerts)
    report = {
        "feature_psi": feature_psi, "psi_alerts": alerts, "psi_warnings": warnings,
        "thresholds": {"warn": PSI_WARN, "alert": PSI_ALERT},
        "prediction_distribution": pred_dist,
        "retraining_recommended": retrain,
        "note": "PSI computed train-vs-holdout as the baseline; wire live traffic into the same check in production.",
    }
    fallback = (f"Computed PSI for {len(feature_psi)} numeric features: {len(alerts)} above the 0.2 alert "
                f"threshold, {len(warnings)} in the 0.1-0.2 watch band. "
                f"Retraining {'recommended' if retrain else 'not needed'}.")
    explanation = agent_explanation("Monitor", f"Context: {context}\nMonitoring report: {report}", fallback)

    # Feed a lesson back into the knowledge base — the system learns across runs
    lesson = (f"Run on dataset with target '{state['target']}' ({task}): best model "
              f"{state['best_model_name']}, holdout {state['deploy_report']['final_holdout_metrics']}. "
              f"HPO improved CV by {state['hpo_report']['improvement']}.")
    knowledge.record_lesson(state["run_id"], lesson)

    return {
        "summary": f"{len(alerts)} drift alerts, {len(warnings)} warnings — retraining "
                   f"{'recommended' if retrain else 'not needed'}",
        "explanation": explanation,
        "data": report,
        "state_update": {"monitor_report": report},
    }
