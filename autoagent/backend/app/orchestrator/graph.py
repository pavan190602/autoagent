"""LangGraph orchestrator.

Wires the six agents into a stateful graph. After every agent it checks
for errors and short-circuits to a terminal failure node instead of
letting a broken state cascade. Progress is persisted per-stage by the
agents themselves, so the API/dashboard can poll live status.
"""
import logging
from langgraph.graph import StateGraph, END
from .state import PipelineState
from .. import db
from ..agents import eda, feature_engineer, model_selector, optimizer, deploy, monitor

log = logging.getLogger("autoagent.orchestrator")

ORDER = [
    ("eda", eda.run),
    ("feature_engineering", feature_engineer.run),
    ("model_selection", model_selector.run),
    ("optimization", optimizer.run),
    ("deployment", deploy.run),
    ("monitoring", monitor.run),
]


def _route_after(next_stage: str):
    def route(state: PipelineState):
        return "fail" if state.get("error") else next_stage
    return route


def build_graph():
    g = StateGraph(PipelineState)
    for name, fn in ORDER:
        g.add_node(name, fn)
    g.add_node("fail", lambda s: s)

    g.set_entry_point(ORDER[0][0])
    for (name, _), (nxt, _) in zip(ORDER, ORDER[1:]):
        g.add_conditional_edges(name, _route_after(nxt), {nxt: nxt, "fail": "fail"})
    g.add_conditional_edges(ORDER[-1][0], _route_after(END), {END: END, "fail": "fail"})
    g.add_edge("fail", END)
    return g.compile()


GRAPH = build_graph()


def execute_run(run_id: str, dataset_path: str, target: str):
    """Entry point used by both the RQ worker and local mode."""
    db.update_run(run_id, status="running")
    try:
        final = GRAPH.invoke({"run_id": run_id, "dataset_path": dataset_path, "target": target},
                             {"recursion_limit": 50})
        if final.get("error"):
            db.update_run(run_id, status="failed", error=final["error"])
        else:
            db.update_run(run_id, status="completed", task_type=final.get("task_type", ""))
    except Exception as e:
        log.exception("Run %s crashed", run_id)
        db.update_run(run_id, status="failed", error=str(e))
