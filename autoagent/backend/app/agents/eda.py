"""Agent 01 — EDA.

Auto-profiles the dataset: dtypes, distributions, correlations, outliers,
missing values, target balance. Produces a JSON report the dashboard
renders and a natural-language insight summary from Claude.
"""
import numpy as np
import pandas as pd
from .base import stage_wrapper, agent_explanation


def _infer_task(y: pd.Series) -> str:
    if not pd.api.types.is_numeric_dtype(y):
        return "classification"
    yv = y.dropna()
    if yv.nunique() <= max(20, int(0.05 * len(yv))) and np.array_equal(yv, yv.astype(int)):
        return "classification"
    return "regression"


@stage_wrapper("eda", "exploratory data analysis best practices for {task_type}")
def run(state, context):
    df = pd.read_csv(state["dataset_path"])
    target = state["target"]
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found. Columns: {list(df.columns)[:30]}")

    task_type = state.get("task_type") or _infer_task(df[target])

    numeric = df.select_dtypes(include=np.number)
    profile = {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "task_type": task_type,
        "missing": {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()},
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "numeric_summary": {},
        "outliers_iqr": {},
        "top_correlations_with_target": {},
        "target_summary": {},
        "duplicate_rows": int(df.duplicated().sum()),
    }

    for c in numeric.columns[:50]:
        s = numeric[c].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        profile["numeric_summary"][c] = {
            "mean": round(float(s.mean()), 4), "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4), "max": round(float(s.max()), 4),
            "skew": round(float(s.skew()), 3),
        }
        if outliers:
            profile["outliers_iqr"][c] = outliers

    if task_type == "classification":
        counts = df[target].value_counts()
        profile["target_summary"] = {str(k): int(v) for k, v in counts.head(20).items()}
        profile["imbalance_ratio"] = round(float(counts.max() / max(counts.min(), 1)), 2)
        if target in numeric.columns:
            numeric = numeric.drop(columns=[target])
    else:
        profile["target_summary"] = profile["numeric_summary"].get(target, {})

    if target in df.columns and pd.api.types.is_numeric_dtype(df[target]) and len(numeric.columns) > 1:
        corr = numeric.corrwith(pd.to_numeric(df[target], errors="coerce")).drop(labels=[target], errors="ignore")
        top = corr.abs().sort_values(ascending=False).head(8)
        profile["top_correlations_with_target"] = {c: round(float(corr[c]), 3) for c in top.index}

    fallback = (
        f"Profiled {profile['n_rows']} rows x {profile['n_cols']} columns; task inferred as {task_type}. "
        f"{len(profile['missing'])} columns contain missing values, {profile['duplicate_rows']} duplicate rows found. "
        + (f"Class imbalance ratio {profile.get('imbalance_ratio')}:1. " if task_type == "classification" else "")
        + (f"Strongest target correlations: {list(profile['top_correlations_with_target'].items())[:3]}." if profile["top_correlations_with_target"] else "")
    )
    explanation = agent_explanation(
        "EDA", f"Best practices context: {context}\nDataset profile: {profile}", fallback
    )

    return {
        "summary": f"{profile['n_rows']} rows, {profile['n_cols']} cols, {task_type}, "
                   f"{len(profile['missing'])} cols with missing values",
        "explanation": explanation,
        "data": profile,
        "state_update": {"df": df, "task_type": task_type, "eda_report": profile},
    }
