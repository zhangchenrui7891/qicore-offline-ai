"""Continue the CPU engineering experiment once or every five hours (Linux)."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/engineering-cycle"
BASE = ROOT / "runs/engineering-100m/checkpoint.pt"
PERIOD = 5 * 3600


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temp, path)


def cycle(lock_fd):
    latest = RUN / "latest.pt"
    candidate = RUN / "candidate"
    candidate.mkdir(exist_ok=True)
    checkpoint = candidate / "checkpoint.pt"
    metrics_path = candidate / "metrics.json"
    pending = candidate / "evaluated.json"

    # Publish a completed evaluation even after interruption between the two renames.
    if not pending.exists():
        if not (checkpoint.is_file() and metrics_path.is_file()):
            # An old metrics file must never authenticate a newly interrupted run.
            metrics_path.unlink(missing_ok=True)
            source = latest if latest.exists() else BASE
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=1",
                    "--module",
                    "qicore_training.trainer.cli",
                    "--model",
                    "100m",
                    "--instructions",
                    "curriculum/train.jsonl",
                    "--resume",
                    str(source),
                    "--output-dir",
                    str(candidate),
                ],
                cwd=ROOT,
                check=True,
                pass_fds=(lock_fd,),
            )
        output = subprocess.check_output(
            [sys.executable, "curriculum/evaluate.py", str(checkpoint)],
            cwd=ROOT,
            text=True,
            pass_fds=(lock_fd,),
        )
        evaluation = json.loads(output)
        metrics = json.loads(metrics_path.read_text())
        if evaluation["step"] != metrics["steps"] or evaluation["total"] < 1:
            raise ValueError("Training and evaluation reports disagree")
        write_json(
            pending,
            {
                "utc": datetime.now(UTC).isoformat(),
                "metrics": metrics,
                "eval": evaluation,
            },
        )

    report = json.loads(pending.read_text())
    step = report["metrics"]["steps"]
    if checkpoint.is_file():
        os.replace(checkpoint, latest)
    elif not latest.is_file():
        raise FileNotFoundError("Missing both the evaluated checkpoint and latest.pt")
    path = RUN / f"step-{step}.json"
    os.replace(pending, path)
    evaluation = report["eval"]
    print(
        f"step={step} exact={evaluation['passed']}/{evaluation['total']} report={path}",
        flush=True,
    )


def schedule_next(due, now):
    """Skip missed slots on the same five-hour grid, with at most one catch-up run."""
    return due + (1 + max(0, int((now - due) // PERIOD))) * PERIOD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "An engineering cycle already holds the worker lock.\n")
        if not args.repeat:
            cycle(lock.fileno())
            return
        schedule = RUN / "schedule.json"
        due = (
            json.loads(schedule.read_text())["next_due"]
            if schedule.exists()
            else time.time()
        )
        while True:
            if due > time.time():
                stamp = datetime.fromtimestamp(due, tz=UTC).isoformat()
                print(f"Next engineering cycle at {stamp}", flush=True)
                time.sleep(max(0, due - time.time()))
                continue
            due = schedule_next(due, time.time())
            # Reserve the slot before starting so process restarts cannot repeat it.
            write_json(schedule, {"next_due": due})
            try:
                cycle(lock.fileno())
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                print(f"Cycle failed: {exc}", file=sys.stderr, flush=True)
            if due <= time.time():
                due = schedule_next(due, time.time())
                write_json(schedule, {"next_due": due})


if __name__ == "__main__":
    main()
