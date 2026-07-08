"""Agent 02 — Feature Engineer.

Builds a leakage-safe sklearn preprocessing pipeline driven by the EDA
report: imputation, scaling, encoding — with a reasoned decision log for
every transformation choice.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from .. import config
from .base import stage_wrapper, agent_explanation

HIGH_CARDINALITY = 50
DROP_MISSING_FRAC = 0.4


@stage_wrapper("feature_engineering", "feature engineering encoding scaling imputation for {task_type}")
def run(state, context):
    df, target, task = state["df"].copy(), state["target"], state["task_type"]
    decisions = []

    df = df.drop_duplicates()
    y = df[target]
    X = df.drop(columns=[target])

    # Drop useless / leaky columns
    for c in list(X.columns):
        frac_missing = X[c].isna().mean()
        if frac_missing > DROP_MISSING_FRAC:
            X = X.drop(columns=[c]); decisions.append(f"Dropped '{c}': {frac_missing:.0%} missing (> {DROP_MISSING_FRAC:.0%} threshold)")
        elif X[c].nunique() <= 1:
            X = X.drop(columns=[c]); decisions.append(f"Dropped '{c}': constant column")
        elif X[c].nunique() == len(X) and X[c].dtype == object:
            X = X.drop(columns=[c]); decisions.append(f"Dropped '{c}': unique per row (identifier)")

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in X.columns if c not in numeric_cols]
    low_card = [c for c in cat_cols if X[c].nunique() <= HIGH_CARDINALITY]
    high_card = [c for c in cat_cols if c not in low_card]

    if numeric_cols:
        decisions.append(f"Numeric ({len(numeric_cols)}): median imputation + standard scaling")
    if low_card:
        decisions.append(f"Low-cardinality categorical ({len(low_card)}): most-frequent imputation + one-hot encoding")
    if high_card:
        decisions.append(f"High-cardinality categorical ({len(high_card)}): ordinal encoding to avoid one-hot feature explosion")

    transformers = []
    if numeric_cols:
        transformers.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                              ("scale", StandardScaler())]), numeric_cols))
    if low_card:
        transformers.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                              ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), low_card))
    if high_card:
        transformers.append(("hicat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                                ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), high_card))
    preprocessor = ColumnTransformer(transformers, remainder="drop")

    # Encode classification targets
    class_labels = None
    if task == "classification":
        y = y.astype(str)
        class_labels = sorted(y.unique().tolist())
        y = y.map({c: i for i, c in enumerate(class_labels)})
        strat = y
    else:
        y = pd.to_numeric(y, errors="coerce")
        keep = y.notna()
        X, y = X[keep], y[keep]
        strat = None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=config.RANDOM_STATE, stratify=strat)
    decisions.append(f"80/20 train/test split{' (stratified)' if strat is not None else ''}: "
                     f"{len(X_train)} train / {len(X_test)} test rows")

    Xt_train = preprocessor.fit_transform(X_train)   # fit on train only — no leakage
    decisions.append("Preprocessing fitted on training split only to prevent leakage")
    feature_names = [str(f) for f in preprocessor.get_feature_names_out()]

    report = {
        "decisions": decisions,
        "n_features_in": int(X.shape[1]),
        "n_features_out": int(Xt_train.shape[1]),
        "numeric_cols": numeric_cols, "onehot_cols": low_card, "ordinal_cols": high_card,
        "class_labels": class_labels,
    }
    fallback = " ".join(decisions)
    explanation = agent_explanation(
        "Feature Engineering",
        f"Best practices: {context}\nDecision log: {decisions}\nFeatures {report['n_features_in']} -> {report['n_features_out']}",
        fallback)

    return {
        "summary": f"{report['n_features_in']} -> {report['n_features_out']} features, {len(decisions)} decisions",
        "explanation": explanation,
        "data": report,
        "state_update": {
            "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
            "preprocessor": preprocessor, "feature_names": feature_names, "fe_report": report,
        },
    }
