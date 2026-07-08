"""RAG knowledge store (Chroma).

Seeded with ML engineering best practices. The orchestrator retrieves
relevant guidance before dispatching each agent so decisions are grounded
in domain knowledge, and each completed run writes a short "lesson"
back so the system learns across runs.

chromadb is optional: if it isn't installed (e.g. minimal local smoke
test) retrieval returns [] and the pipeline proceeds.
"""
import logging
from . import config

log = logging.getLogger("autoagent.knowledge")

_SEED_DOCS = [
    ("bp-missing", "If a feature has more than 40 percent missing values, prefer dropping it over imputing. For numeric features under that threshold use median imputation; for categorical use most-frequent or an explicit 'missing' category."),
    ("bp-cardinality", "High-cardinality categorical features (over 50 unique values) should use target or frequency encoding rather than one-hot encoding to avoid feature explosion."),
    ("bp-imbalance", "For classification with class imbalance worse than 1:4, use class weights or stratified sampling, and prefer PR-AUC or F1 over raw accuracy as the selection metric."),
    ("bp-leakage", "Fit all preprocessing (scalers, encoders, imputers) on the training split only, inside a pipeline, to avoid data leakage into validation metrics."),
    ("bp-trees-scaling", "Tree-based models (random forest, gradient boosting, XGBoost) do not require feature scaling; linear models and neural networks do."),
    ("bp-hpo", "Bayesian hyperparameter optimization (TPE) typically finds good XGBoost configurations within 15-30 trials. Tune learning_rate, max_depth, n_estimators, subsample and colsample_bytree first."),
    ("bp-drift", "Population Stability Index (PSI) above 0.2 on a key feature indicates significant drift and is a reasonable retraining trigger; 0.1-0.2 warrants monitoring."),
    ("bp-small-data", "With fewer than 1000 rows prefer simpler models and k-fold cross-validation over a single holdout split; report the std of CV scores."),
]

_collection = None
try:
    import chromadb
    _chroma = chromadb.PersistentClient(path=config.CHROMA_DIR)
    _collection = _chroma.get_or_create_collection("ml_knowledge")
    if _collection.count() == 0:
        _collection.add(ids=[d[0] for d in _SEED_DOCS], documents=[d[1] for d in _SEED_DOCS])
        log.info("Seeded knowledge base with %d best-practice docs", len(_SEED_DOCS))
except Exception as e:
    log.warning("Chroma unavailable, RAG disabled: %s", e)


def retrieve(query: str, k: int = 3) -> list[str]:
    if _collection is None:
        return []
    try:
        res = _collection.query(query_texts=[query], n_results=min(k, _collection.count()))
        return res["documents"][0] if res["documents"] else []
    except Exception as e:
        log.warning("Knowledge retrieval failed: %s", e)
        return []


def record_lesson(run_id: str, lesson: str) -> None:
    if _collection is None or not lesson:
        return
    try:
        _collection.add(ids=[f"lesson-{run_id}"], documents=[lesson])
    except Exception as e:
        log.warning("Could not record lesson: %s", e)
