"""Persistence layer. Postgres in docker-compose, SQLite locally —
same SQLAlchemy models either way."""
import uuid, datetime as dt
from sqlalchemy import create_engine, Column, String, DateTime, JSON, Text
from sqlalchemy.orm import declarative_base, sessionmaker
from . import config

engine = create_engine(config.DATABASE_URL, future=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)
Base = declarative_base()

STAGES = ["eda", "feature_engineering", "model_selection", "optimization", "deployment", "monitoring"]


class Run(Base):
    __tablename__ = "runs"
    id = Column(String, primary_key=True, default=lambda: uuid.uuid4().hex[:12])
    dataset_path = Column(String, nullable=False)
    dataset_name = Column(String, nullable=False)
    target = Column(String, nullable=False)
    task_type = Column(String, default="")          # classification | regression
    status = Column(String, default="queued")       # queued | running | completed | failed
    current_stage = Column(String, default="")
    stages = Column(JSON, default=dict)             # stage -> {status, summary, explanation, data}
    error = Column(Text, default="")
    created_at = Column(DateTime, default=dt.datetime.utcnow)
    updated_at = Column(DateTime, default=dt.datetime.utcnow, onupdate=dt.datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id, "dataset_name": self.dataset_name, "target": self.target,
            "task_type": self.task_type, "status": self.status,
            "current_stage": self.current_stage, "stages": self.stages or {},
            "error": self.error, "created_at": self.created_at.isoformat() + "Z",
            "updated_at": self.updated_at.isoformat() + "Z",
        }


def init_db():
    Base.metadata.create_all(engine)


def update_run(run_id: str, **fields):
    with SessionLocal() as s:
        run = s.get(Run, run_id)
        if not run:
            return
        for k, v in fields.items():
            setattr(run, k, v)
        s.commit()


def set_stage(run_id: str, stage: str, payload: dict):
    """Merge one stage's result into the run record (JSON column needs reassignment)."""
    with SessionLocal() as s:
        run = s.get(Run, run_id)
        if not run:
            return
        stages = dict(run.stages or {})
        stages[stage] = payload
        run.stages = stages
        run.current_stage = stage
        s.commit()
