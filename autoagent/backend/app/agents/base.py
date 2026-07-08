"""Shared agent plumbing: every agent reports progress to the DB,
retrieves RAG context, and asks Claude to explain its decisions."""
import logging, time, traceback
from .. import db, knowledge, llm

log = logging.getLogger("autoagent.agents")


def stage_wrapper(stage_name: str, query: str):
    """Decorator: mark stage running -> execute -> persist result/explanation."""
    def deco(fn):
        def inner(state):
            run_id = state["run_id"]
            db.set_stage(run_id, stage_name, {"status": "running", "started_at": time.time()})
            context = knowledge.retrieve(query.format(**{k: state.get(k, "") for k in ("target", "task_type")}))
            try:
                result = fn(state, context)
                payload = {
                    "status": "done",
                    "summary": result.get("summary", ""),
                    "explanation": result.get("explanation", ""),
                    "data": result.get("data", {}),
                    "finished_at": time.time(),
                }
                db.set_stage(run_id, stage_name, payload)
                return result.get("state_update", {})
            except Exception as e:
                log.error("Agent %s failed: %s\n%s", stage_name, e, traceback.format_exc())
                db.set_stage(run_id, stage_name, {"status": "failed", "error": str(e)})
                return {"error": f"{stage_name}: {e}"}
        return inner
    return deco


def agent_explanation(agent: str, prompt: str, fallback: str) -> str:
    system = (
        f"You are the {agent} agent inside AutoAgent, an autonomous ML engineering system. "
        "Explain your decisions to an ML engineer in 3-6 crisp sentences. "
        "Be specific about the numbers you were given. No preamble."
    )
    return llm.explain(system, prompt, fallback)
