"""Shared LangGraph state passed between agents.

Heavy objects (dataframes, fitted models) live in memory for the duration
of the run; everything reportable is JSON-serializable and mirrored into
Postgres after every agent so the dashboard can poll live progress.
"""
from typing import TypedDict, Any, Optional
import pandas as pd


class PipelineState(TypedDict, total=False):
    run_id: str
    dataset_path: str
    target: str
    task_type: str                 # classification | regression

    df: pd.DataFrame               # raw
    X_train: Any; X_test: Any; y_train: Any; y_test: Any
    preprocessor: Any              # fitted sklearn ColumnTransformer
    feature_names: list

    eda_report: dict
    fe_report: dict
    candidates: list               # model comparison results
    best_model_name: str
    best_model: Any                # fitted estimator (post-HPO)
    hpo_report: dict
    deploy_report: dict
    monitor_report: dict

    error: Optional[str]
