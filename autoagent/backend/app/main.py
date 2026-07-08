"""FastAPI gateway.

Endpoints:
  POST /api/datasets              upload a CSV
  POST /api/runs                  start a pipeline run (queued to Redis, or
                                  background task when Redis isn't configured)
  GET  /api/runs                  list runs
  GET  /api/runs/{id}             live status + per-stage results
  GET  /api/runs/{id}/artifacts   list generated deploy artifacts
  GET  /api/runs/{id}/artifacts/{name}   download one
  POST /api/runs/{id}/chat        ask Claude about a completed run
"""
import shutil, uuid
from pathlib import Path
from fastapi import FastAPI, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from . import config, db, llm
from .db import SessionLocal, Run

app = FastAPI(title="AutoAgent API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_queue = None
if config.REDIS_URL:
    try:
        from redis import Redis
        from rq import Queue
        _queue = Queue("autoagent", connection=Redis.from_url(config.REDIS_URL))
    except Exception:
        _queue = None


@app.on_event("startup")
def startup():
    db.init_db()


@app.get("/api/health")
def health():
    return {"status": "ok", "queue": "redis" if _queue else "in-process",
            "llm": llm.available(), "llm_provider": llm.provider()}


@app.post("/api/datasets")
async def upload_dataset(file: UploadFile):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Upload a .csv file")
    dataset_id = uuid.uuid4().hex[:10]
    dest = config.UPLOAD_DIR / f"{dataset_id}_{Path(file.filename).name}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    # Peek at columns so the UI can offer a target selector
    import csv
    with dest.open() as f:
        header = next(csv.reader(f), [])
    return {"dataset_id": dataset_id, "path": str(dest), "filename": file.filename, "columns": header}


class RunRequest(BaseModel):
    dataset_path: str
    target: str


@app.post("/api/runs")
def start_run(req: RunRequest, background: BackgroundTasks):
    path = Path(req.dataset_path)
    if not path.exists() or config.UPLOAD_DIR not in path.parents:
        raise HTTPException(400, "Unknown dataset path — upload via /api/datasets first")
    with SessionLocal() as s:
        run = Run(dataset_path=str(path), dataset_name=path.name.split("_", 1)[-1], target=req.target)
        s.add(run); s.commit(); run_id = run.id

    from .orchestrator.graph import execute_run
    if _queue:
        _queue.enqueue(execute_run, run_id, str(path), req.target, job_timeout=3600)
    else:
        background.add_task(execute_run, run_id, str(path), req.target)
    return {"run_id": run_id, "status": "queued"}


@app.get("/api/runs")
def list_runs():
    with SessionLocal() as s:
        runs = s.query(Run).order_by(Run.created_at.desc()).limit(50).all()
        return [{k: r.to_dict()[k] for k in
                 ("id", "dataset_name", "target", "task_type", "status", "current_stage", "created_at")}
                for r in runs]


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    with SessionLocal() as s:
        run = s.get(Run, run_id)
        if not run:
            raise HTTPException(404, "Run not found")
        return run.to_dict()


@app.get("/api/runs/{run_id}/artifacts")
def list_artifacts(run_id: str):
    deploy_dir = config.ARTIFACT_DIR / run_id / "deploy"
    if not deploy_dir.exists():
        return {"artifacts": []}
    return {"artifacts": sorted(p.name for p in deploy_dir.iterdir() if p.is_file())}


@app.get("/api/runs/{run_id}/artifacts/{name}")
def download_artifact(run_id: str, name: str):
    path = (config.ARTIFACT_DIR / run_id / "deploy" / name).resolve()
    if not path.is_file() or config.ARTIFACT_DIR.resolve() not in path.parents:
        raise HTTPException(404, "Artifact not found")
    return FileResponse(path, filename=name)


class ChatRequest(BaseModel):
    question: str


@app.post("/api/runs/{run_id}/chat")
def chat_about_run(run_id: str, req: ChatRequest):
    with SessionLocal() as s:
        run = s.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    if not llm.available():
        return {"answer": "LLM chat is disabled — set ANTHROPIC_API_KEY to enable it. "
                          "All stage explanations are still available in the run report."}
    stages = {k: {kk: vv for kk, vv in v.items() if kk in ("summary", "explanation", "data")}
              for k, v in (run.stages or {}).items()}
    answer = llm.explain(
        "You are AutoAgent's run analyst. Answer questions about this completed ML pipeline run "
        "using only the report provided. Be concise and quantitative.",
        f"Run report: {stages}\n\nQuestion: {req.question}",
        "Report unavailable.", max_tokens=800)
    return {"answer": answer}
