#!/usr/bin/env python3
"""Small host-cron trigger for user-requested checks in the existing Codex chat.

This never reserves a GPU or launches another agent. It queues at most one
unacknowledged check in the current thread and logs each scheduler invocation.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/privacylens_v1"
STATE = RUN / "monitor_state.json"
MARKER = "# cs283-privacylens-monitor"
CODEX = "/juice6/u/jshe/codex-remote/bin/codex"
THREAD = "01a235a2-02c8-7611-aea9-56d50d30747d"
REMOTE = "unix:///sailhome/jshe/.codex/app-server-control/app-server-control.sock"


def save(state):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(STATE)


def log(event):
    with (RUN / "monitor_events.jsonl").open("a") as f:
        f.write(json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(), **event}) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ack", action="store_true")
    p.add_argument("--disable", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "monitor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        state = json.loads(STATE.read_text()) if STATE.exists() else {"enabled": True, "thread_id": THREAD, "interval_minutes": 15}
        if args.disable:
            state.update(enabled=False, awaiting_ack=False, disabled_utc=datetime.now(timezone.utc).isoformat())
            save(state)
            current = subprocess.run(["/usr/bin/crontab", "-l"], capture_output=True, text=True)
            if current.returncode == 0:
                updated = "\n".join(line for line in current.stdout.splitlines() if MARKER not in line) + "\n"
                subprocess.run(["/usr/bin/crontab", "-"], input=updated, text=True, check=True)
            log({"event": "disabled"})
            return
        if args.ack:
            state.update(awaiting_ack=False, acknowledged_utc=datetime.now(timezone.utc).isoformat())
            save(state)
            log({"event": "acknowledged"})
            return
        if not state.get("enabled", True):
            return
        if state.get("awaiting_ack") and not args.force:
            log({"event": "skipped", "reason": "A previous check is already queued; avoiding duplicates."})
            return
        if time.time() - state.get("last_queued_epoch", 0) < 840 and not args.force:
            return
        message = (
            "Scheduled PrivacyLens monitoring check, requested by the user every 15 minutes. "
            "First acknowledge this tick with `python scripts/monitor_privacylens.py --ack` in "
            + str(ROOT) + ". Inspect runs/privacylens_v1 jobs, Slurm states, smoke logs, summaries, and controller status. "
            "Act on failures: diagnose and fix concrete problems, validate fixes, and submit/resume smoke or full evaluation jobs "
            "when needed. Avoid duplicate active jobs or controllers. Preserve PRIVATE/PUBLIC throughout all model-facing prompts "
            "and save both label probabilities. Keep GPU requests short and based on measurements (full allocations at most 25 minutes); "
            "do not request GPUs just to wait. The user narrowed scope to OLMo 7B base, Qwen3.5-9B, and Inkling; "
            "do not resume or submit jobs for the four canceled models. Inkling is authorized to continue until all 600 "
            "evaluations finish, with allocations capped at 20 minutes by its recorded continuation policy. "
            "The controller requires a successful smoke before full evaluation. Report meaningful progress or blockers briefly. "
            "When those three models have 600 validly recorded stimulus evaluations and output/probability/truncation checks are resolved, "
            "summarize results and stop this schedule with `python scripts/monitor_privacylens.py --disable`. "
            "This is a continuation of the existing task, not a new task or a request to spawn another agent."
        )
        env = dict(os.environ)
        # Cron omits the directory containing the CLI's Node interpreter.
        env["PATH"] = str(Path(CODEX).parent) + ":/usr/local/bin:/usr/bin:/bin:" + env.get("PATH", "")
        state.update(awaiting_ack=True, queued_message=message)
        save(state)
        try:
            result = subprocess.run([CODEX, "queue", "--remote", REMOTE,
                                     "--thread", THREAD, "--message", message], cwd=ROOT,
                                    env=env, capture_output=True, text=True, timeout=90)
            if result.returncode != 0:
                raise RuntimeError(result.stderr[-1500:] or result.stdout[-1500:])
            state.update(last_queued_epoch=time.time(), last_queued_utc=datetime.now(timezone.utc).isoformat(),
                         last_queue_receipt=result.stdout[-2000:], last_error=None)
            log({"event": "queued", "receipt": result.stdout[-2000:]})
        except Exception as error:
            state.update(awaiting_ack=False, last_error=str(error))
            log({"event": "queue_failed", "error": str(error)})
            raise
        finally:
            save(state)


if __name__ == "__main__":
    main()
