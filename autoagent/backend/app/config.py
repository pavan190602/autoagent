"""Central configuration. Everything is env-driven so the same code runs
in docker-compose, in the cloud, or as a bare local process."""
import os
from pathlib import Path

BASE_DIR = Path(os.getenv("AUTOAGENT_HOME", Path(__file__).resolve().parent.parent))
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", BASE_DIR / "artifacts"))
UPLOAD_DIR = ARTIFACT_DIR / "uploads"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'autoagent.db'}")
REDIS_URL = os.getenv("REDIS_URL", "")           # empty => in-process background tasks
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "")  # empty => skip mlflow logging
# LLM providers — set any ONE of these keys; picked in this priority order.
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")      # paid
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")            # free tier: aistudio.google.com
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")                # free tier: console.groq.com
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
CHROMA_DIR = os.getenv("CHROMA_DIR", str(ARTIFACT_DIR / "chroma"))

OPTUNA_TRIALS = int(os.getenv("OPTUNA_TRIALS", "15"))
RANDOM_STATE = 42
