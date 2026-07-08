"""MLflow integration with graceful degradation."""
import logging, contextlib
from . import config

log = logging.getLogger("autoagent.tracking")

_mlflow = None
if config.MLFLOW_TRACKING_URI:
    try:
        import mlflow
        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment("autoagent")
        _mlflow = mlflow
    except Exception as e:  # pragma: no cover
        log.warning("MLflow unavailable: %s", e)


@contextlib.contextmanager
def run_context(name: str, tags: dict | None = None):
    if _mlflow is None:
        yield None
        return
    with _mlflow.start_run(run_name=name, tags=tags or {}):
        yield _mlflow


def log_metrics(metrics: dict, step: int | None = None):
    if _mlflow is None:
        return
    try:
        _mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}, step=step)
    except Exception as e:
        log.warning("mlflow log_metrics failed: %s", e)


def log_params(params: dict):
    if _mlflow is None:
        return
    try:
        _mlflow.log_params(params)
    except Exception as e:
        log.warning("mlflow log_params failed: %s", e)
