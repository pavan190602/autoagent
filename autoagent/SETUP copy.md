# AutoAgent — Setup Guide

Two ways to run it. Path A is the full stack (what you'd demo). Path B is a zero-service local run (fastest way to see the pipeline work).

---

## Path A — Full stack with Docker (recommended)

### Prerequisites
- Docker Desktop (or Docker Engine + Compose v2) — verify with `docker compose version`
- ~4 GB free RAM for the containers
- Optional: one LLM API key for AI-generated explanations and run chat — **Gemini's free tier needs no credit card** (https://aistudio.google.com/apikey)

### Steps

**1. Clone and configure**
```bash
git clone https://github.com/pavan190602/autoagent.git
cd autoagent
cp .env.example .env
```

Edit `.env` if you want LLM explanations (optional — everything runs without it). Set **any one** of these:
```
GEMINI_API_KEY=...        # free tier, no credit card: aistudio.google.com/apikey
GROQ_API_KEY=...          # free tier: console.groq.com
ANTHROPIC_API_KEY=...     # paid: console.anthropic.com
OPTUNA_TRIALS=15
```
Provider is auto-detected from whichever key is present (priority: Anthropic → Gemini → Groq). The dashboard header shows the active provider. Free-tier rate limits (~10 RPM on Gemini Flash) are plenty — a run makes only ~6 LLM calls.

**2. Build and start everything**
```bash
docker compose up --build
```

First build takes a few minutes (installs the ML stack). You'll see six services come up: `api`, `worker`, `frontend`, `postgres`, `redis`, `mlflow`.

**3. Open the apps**

| Service | URL | What you'll see |
|---|---|---|
| Dashboard | http://localhost:3000 | Upload CSV → live agent trace → results |
| API docs | http://localhost:8000/docs | Interactive OpenAPI console |
| MLflow | http://localhost:5000 | Experiment tracking for every run |

**4. Run your first pipeline**
1. On the dashboard, drop in a CSV (use `backend/sample_churn.csv` from the repo if you don't have one handy)
2. Pick the target column (`churn` for the sample)
3. Hit **Run the pipeline** and watch the six agents execute live
4. When it completes: model comparison table, HPO trial chart, drift analysis, feature-engineering decision log, and downloadable deployment artifacts

**5. Stop / reset**
```bash
docker compose down          # stop
docker compose down -v       # stop + wipe Postgres/MLflow/artifact volumes
```

---

## Path B — Local mode, zero services

Runs the identical 6-agent pipeline with SQLite. No Docker, Redis, Postgres, or MLflow.

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m app.run_local sample_churn.csv --target churn
```

Expected output:
```
run_id=51be8cbf69c4
[  done] eda: 1215 rows, 8 cols, classification, 2 cols with missing values
[  done] feature_engineering: 7 -> 10 features, 5 decisions
[  done] model_selection: gradient_boosting selected (f1_weighted=0.7813)
[  done] optimization: gradient_boosting: CV 0.7813 -> 0.7813 in 10 trials (kept baseline)
[  done] deployment: Packaged gradient_boosting — holdout {'accuracy': 0.8083, ...}
[  done] monitoring: 0 drift alerts, 0 warnings — retraining not needed

status=completed
```

The full JSON report lands next to the script; deployment artifacts land in `artifacts/<run_id>/deploy/`.

You can also run the API + dashboard locally without Docker:
```bash
# terminal 1 — API (uses SQLite + in-process background tasks)
cd backend && uvicorn app.main:app --reload

# terminal 2 — dashboard (Vite proxies /api to :8000)
cd frontend && npm install && npm run dev
# open http://localhost:5173
```

---

## Serving a trained model

Every completed run generates a standalone, deployable model API:

```bash
cd backend/artifacts/<run_id>/deploy
docker build -t autoagent-model .
docker run -p 8080:8080 autoagent-model

curl -X POST localhost:8080/predict -H 'Content-Type: application/json' -d '{
  "records": [{
    "tenure_months": 3, "monthly_charges": 89.5, "support_tickets": 4,
    "contract": "month-to-month", "city": "city_12", "autopay": "no"
  }]
}'
# {"predictions": ["yes"], "model": "gradient_boosting"}
```

`GET /health` on the same server returns the run id and model name.

---

## Configuration reference

All settings are environment variables (see `backend/app/config.py`):

| Variable | Default | Effect |
|---|---|---|
| `GEMINI_API_KEY` | empty | Free-tier LLM explanations + `/api/runs/{id}/chat` |
| `GROQ_API_KEY` | empty | Alternative free-tier LLM provider |
| `ANTHROPIC_API_KEY` | empty | Claude as the LLM provider (paid) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Free-tier eligible Gemini model |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-6` | Claude model |
| `OPTUNA_TRIALS` | `15` | Bayesian HPO budget per run |
| `DATABASE_URL` | SQLite file | Set to Postgres in compose |
| `REDIS_URL` | empty | Empty = in-process background tasks; set = RQ worker queue |
| `MLFLOW_TRACKING_URI` | empty | Empty = skip MLflow logging |
| `ARTIFACT_DIR` | `backend/artifacts` | Where uploads, models, and deploy bundles are written |

---

## Troubleshooting

**`docker compose up` fails on the backend build** — usually a network hiccup pulling the ML wheels. Re-run; pip's cache resumes.

**Dashboard shows "Upload failed — 400"** — the file must be a `.csv` with a header row. Excel files need export to CSV first.

**Run stuck in `queued`** — check the worker container: `docker compose logs worker`. If it crashed on a bad dataset, logs show the agent traceback; the run record will flip to `failed` with the error.

**Everything says "llm fallback" in the header** — expected when no LLM key is set. The pipeline is fully functional; explanations are template-based instead of LLM-generated.

**Gemini returns 429 RESOURCE_EXHAUSTED** — you hit the free-tier rate limit. The client already retries once after 10s; if it persists, you've hit the daily cap — wait for the reset (midnight Pacific) or switch to `GROQ_API_KEY`.

**Port already in use** — remap in `docker-compose.yml` (e.g. `"3001:80"` for the frontend).

**XGBoost import error on Apple Silicon (local mode)** — `brew install libomp`, then reinstall: `pip install --force-reinstall xgboost`.

**Optuna run is slow** — lower the budget: `OPTUNA_TRIALS=5` in `.env` (compose) or inline for local mode: `OPTUNA_TRIALS=5 python -m app.run_local ...`.
