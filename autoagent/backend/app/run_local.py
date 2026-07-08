"""Local mode — run the full 6-agent pipeline on a CSV with zero services.

    python -m app.run_local path/to/data.csv --target price

Uses SQLite, skips Redis/MLflow/Chroma if not configured. Prints each
stage's summary as it completes and dumps the final report as JSON.
"""
import argparse, json, sys, threading, time
from . import db
from .db import SessionLocal, Run
from .orchestrator.graph import execute_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--target", required=True)
    args = ap.parse_args()

    db.init_db()
    with SessionLocal() as s:
        run = Run(dataset_path=args.csv, dataset_name=args.csv.split("/")[-1], target=args.target)
        s.add(run); s.commit(); run_id = run.id
    print(f"run_id={run_id}")

    done = threading.Event()
    def watch():
        seen = set()
        def flush():
            with SessionLocal() as s:
                r = s.get(Run, run_id)
                for stage, info in (r.stages or {}).items():
                    key = (stage, info.get("status"))
                    if key not in seen and info.get("status") in ("done", "failed"):
                        seen.add(key)
                        print(f"[{info['status']:>6}] {stage}: {info.get('summary') or info.get('error','')}")
        while not done.is_set():
            flush()
            time.sleep(0.5)
        flush()  # final pass so the last stage always prints
    t = threading.Thread(target=watch, daemon=True); t.start()

    execute_run(run_id, args.csv, args.target)
    done.set(); t.join(timeout=5)

    with SessionLocal() as s:
        r = s.get(Run, run_id)
        print(f"\nstatus={r.status}" + (f" error={r.error}" if r.error else ""))
        out = f"run_{run_id}_report.json"
        with open(out, "w") as f:
            json.dump(r.to_dict(), f, indent=2, default=str)
        print(f"full report -> {out}")
        sys.exit(0 if r.status == "completed" else 1)


if __name__ == "__main__":
    main()
