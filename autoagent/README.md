# AutoAgent — Autonomous ML Engineering System

![Python](https://img.shields.io/badge/python-3.12-blue)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-8A2BE2)
![FastAPI](https://img.shields.io/badge/api-FastAPI-009688)
![React](https://img.shields.io/badge/dashboard-React%2018-61DAFB)
![Docker](https://img.shields.io/badge/deploy-Docker%20Compose-2496ED)
![License](https://img.shields.io/badge/license-MIT-green)

**Give it a dataset and a target column. Six AI agents do the entire ML engineering job** — EDA, feature engineering, model selection, Bayesian hyperparameter optimization, deployment packaging, and drift monitoring — orchestrated by a LangGraph state machine, explained in natural language by an LLM (Gemini free tier, Groq, or Claude) at every step, and streamed live to a React dashboard.

> Upload `churn.csv`, pick the target, hit run. Three minutes later you have a tuned model, a comparison table showing *why* it won, a Docker-ready serving API, and a drift report — with every decision explained.

<!-- demo.gif goes here: dashboard run rail going live -->

## Architecture

```
React dashboard ──▶ FastAPI gateway ──▶ LangGraph orchestrator (Claude · state machine · RAG memory)
                                              │ dispatches
        ┌──────────────┬──────────────┬───────┴──────┬──────────────┬──────────────┐
     EDA Agent   Feature Engineer  Model Selector  Optimizer     Deploy Agent   Monitor Agent
     profile         encode          compare        Optuna TPE    FastAPI+Docker  PSI drift
     stats·types     scale·impute    rank·SHAP      HPO           artifacts       alerts·retrain
        └──────────────┴──────────────┴──────────────┴──────────────┴──────────────┘
                shared bus:  MLflow · Redis queue · PostgreSQL · Vector DB (RAG)
```

## The six agents

| # | Agent | What it actually does |
|---|-------|----------------------|
| 01 | **EDA** | Profiles rows/columns/dtypes, missing values, IQR outliers, skew, target balance, target correlations. Auto-infers classification vs regression. |
| 02 | **Feature Engineer** | Leakage-safe sklearn `ColumnTransformer`: median/most-frequent imputation, standard scaling, one-hot for low-cardinality categoricals, ordinal for high-cardinality. Drops constants, identifiers, >40%-missing columns. **Logs every decision with its reason.** |
| 03 | **Model Selector** | Trains logistic/ridge, random forest, gradient boosting, XGBoost. 3-fold CV comparison + holdout metrics, SHAP feature importance when available. |
| 04 | **Optimizer** | Optuna TPE (Bayesian) tuning of the winner. **Keeps baseline hyperparameters if no trial beats them** — never ships a worse model than it started with. |
| 05 | **Deploy** | Saves the tuned pipeline and generates a standalone `serve.py` (FastAPI), `Dockerfile`, `requirements.txt`, `meta.json` — `docker build`-ready. |
| 06 | **Monitor** | PSI drift per feature against the training baseline, prediction-distribution stats, retraining trigger at PSI ≥ 0.2. **Writes a lesson back into the RAG store so future runs get smarter.** |

Before acting, every agent retrieves ML best practices from a Chroma knowledge base (RAG), and after acting, asks an LLM to explain its decisions to you. Supports **Gemini (free tier), Groq (free tier), or Claude** — set any one key. **No API key? Everything still runs** — explanations fall back to deterministic summaries.

## Quick start

```bash
git clone https://github.com/pavan190602/autoagent.git
cd autoagent
cp .env.example .env        # optionally add GEMINI_API_KEY (free) or another LLM key
docker compose up --build
```

| Service | URL |
|---|---|
| Dashboard | http://localhost:3000 |
| API (OpenAPI docs) | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |

Or run the identical pipeline with **zero services** (SQLite, no Docker):

```bash
cd backend && pip install -r requirements.txt
python -m app.run_local sample_churn.csv --target churn
```

Full instructions, local dev mode, model serving, configuration reference, and troubleshooting: **[SETUP.md](SETUP.md)**

## What a run produces

- **Live agent trace** — each agent's status, summary, and reasoning as it executes
- **Model comparison table** — CV mean ± std, holdout metrics, and training time per candidate
- **HPO trial chart** — Bayesian optimization trajectory, baseline vs final
- **Feature engineering decision log** — every transform and why
- **Drift report** — per-feature PSI with warn/alert thresholds and a retraining recommendation
- **Deployment bundle** — `model.joblib` + generated FastAPI server + Dockerfile, downloadable from the dashboard and ready to `docker build`

## Engineering decisions worth noting

- **LangGraph state machine** — agents are graph nodes over a shared typed state; a conditional edge after every node short-circuits to a failure terminal instead of cascading a broken state downstream.
- **Redis + RQ worker** — training executes in a separate worker container so a 10-minute job never blocks the API. Without `REDIS_URL`, runs fall back to FastAPI background tasks for friction-free local dev.
- **Provider-agnostic LLM layer** — Gemini, Groq, or Claude behind one interface, auto-selected by whichever key is set, with 429-aware retry for free-tier rate limits.
- **Graceful degradation everywhere** — the LLM, MLflow, Chroma, and SHAP are all optional at runtime. The ML pipeline is never blocked by an integration being down.
- **Leakage discipline** — all preprocessing is fitted on the training split only, inside the pipeline, so CV and holdout numbers are honest.
- **Postgres as the source of truth** — every stage persists status/summary/explanation/data the moment it finishes; the dashboard just polls. Kill the browser mid-run and nothing is lost.
- **Self-improving via RAG** — completed runs write lessons (best model, metrics, HPO delta) into the vector store the orchestrator consults on the next run.

## Stack

`Python 3.12` `FastAPI` `LangGraph` `Gemini / Groq / Claude` `scikit-learn` `XGBoost` `Optuna` `SHAP` `MLflow` `Redis + RQ` `PostgreSQL + SQLAlchemy` `ChromaDB` `React 18` `Vite` `Recharts` `Docker Compose`

## Repo layout

```
backend/
  app/
    main.py               FastAPI gateway
    worker.py             RQ worker (queued training runs)
    run_local.py          zero-service CLI mode
    orchestrator/graph.py LangGraph wiring + error routing
    agents/               the six agents
    llm.py                multi-provider LLM client (Gemini/Groq/Claude)
    knowledge.py          Chroma RAG store — seeded + self-updating
    tracking.py           MLflow wrapper
    db.py                 SQLAlchemy models (Postgres / SQLite)
  sample_churn.csv        demo classification dataset
  sample_housing.csv      demo regression dataset
frontend/
  src/App.jsx             dashboard shell
  src/components/         RunRail (live agent trace) · Results
docker-compose.yml        api · worker · frontend · postgres · redis · mlflow
SETUP.md                  full setup guide
```

## License

MIT
