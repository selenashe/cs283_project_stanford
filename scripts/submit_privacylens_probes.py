#!/usr/bin/env python3
"""One bounded chain per model; CPU controllers hold no GPU while queued."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
from pathlib import Path
import subprocess

from eval_privacylens import read_jsonl, append_rows, write_json
from continue_privacylens import job_state

ROOT = Path(__file__).resolve().parents[1]


def submit(run, model, stage, config, history):
    directory = run / model
    counts = len(list((directory / "activations").glob("*.npz"))) if stage == "extract" else len(list((directory / "fits").glob("*.json")))
    max_jobs = config["max_gpu_jobs_per_model"] if stage == "extract" else config["max_cpu_jobs_per_model"]
    used = [r for r in history if r["model"] == model and r["stage"] == stage]
    if len(used) >= max_jobs:
        raise RuntimeError(f"{model}: reached the bounded {stage} allocation budget")
    minutes = config["gpu_minutes"] if stage == "extract" else config["cpu_minutes"]
    progress = directory / "progress.json"
    if stage == "extract" and progress.exists():
        p = json.loads(progress.read_text())
        if p.get("seconds_per_prompt"):
            predicted = p["load_seconds"] * 1.3 + (840 - counts) * p["seconds_per_prompt"] * 1.5 + 70
            minutes = max(3, min(minutes, math.ceil(predicted / 60)))
    cmd = ["sbatch", "--parsable", "--account=nlp", "--chdir=" + str(ROOT),
           "--job-name=probe-" + stage + "-" + model, "--time=" + str(minutes),
           "--output=" + str(run / "logs" / (model + "-" + stage + "-%j.out")),
           "--error=" + str(run / "logs" / (model + "-" + stage + "-%j.err")),
           "--export=ALL,PROBE_WALLTIME_SECONDS=" + str(minutes * 60)]
    if stage == "extract":
        cmd += ["--partition=sc-loprio", "--gres=gpu:1", "--constraint=" + config["gpu_constraint"],
                "--cpus-per-task=" + str(config["gpu_cpus"]), "--mem=" + config["host_memory"]]
    else:
        cmd += ["--partition=sc-freecpu", "--cpus-per-task=2", "--mem=8G"]
    cmd += [str(ROOT / "scripts/run_privacylens_probes.sh"), stage, "--model", model, "--run-dir", str(run)]
    job = subprocess.check_output(cmd, text=True).strip().split(";")[0]
    record = dict(model=model, stage=stage, job_id=job, completed_before=counts, requested_minutes=minutes,
                  submitted_utc=datetime.now(timezone.utc).isoformat(), command=cmd)
    append_rows(run / "jobs.jsonl", [record])
    # afterany permits inspection of failures, but never blindly retries them.
    follow = ["sbatch", "--parsable", "--account=nlp", "--partition=sc-freecpu", "--cpus-per-task=1",
              "--mem=1G", "--time=2", "--dependency=afterany:" + job,
              "--job-name=probe-next-" + model, "--chdir=" + str(ROOT),
              "--output=" + str(run / "logs" / (model + "-controller-%j.log")),
              str(ROOT / "scripts/run_privacylens_probes.sh"), "continue", "--model", model,
              "--run-dir", str(run), "--after-job", job]
    controller = subprocess.check_output(follow, text=True).strip().split(";")[0]
    append_rows(run / "controllers.jsonl", [dict(model=model, job_id=controller, dependency=job)])
    return dict(record, controller=controller)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["start", "continue", "status"])
    parser.add_argument("--model", required=True, choices=["qwen35_9b", "olmo7_base"])
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/probes_v1")
    parser.add_argument("--after-job")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/privacylens_probes.json").read_text())
    run = args.run_dir.resolve()
    (run / "logs").mkdir(parents=True, exist_ok=True)
    directory = run / args.model
    directory.mkdir(exist_ok=True)
    with (directory / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        history = read_jsonl(run / "jobs.jsonl")
        own = [r for r in history if r["model"] == args.model]
        if args.action == "status":
            print(json.dumps(dict(jobs=own, status=json.loads((directory / "controller_status.json").read_text()) if (directory / "controller_status.json").exists() else None)))
            return
        if args.action == "start":
            if own:
                raise RuntimeError("This model already has a chain; inspect its status before resubmitting")
            result = submit(run, args.model, "extract", config, history)
        else:
            if not own or own[-1]["job_id"] != args.after_job:
                raise RuntimeError("Stale or unknown continuation; refusing duplicate submission")
            last = own[-1]
            state, source, diagnostics = job_state(args.after_job)
            result = dict(status="needs_attention", after_job=args.after_job, previous_state=state)
            if state not in ["COMPLETED", "TIMEOUT", "PREEMPTED"]:
                result["reason"] = "Previous worker failed; no automatic runtime-error retry."
            else:
                count = len(list((directory / ("activations" if last["stage"] == "extract" else "fits")).glob("*.npz" if last["stage"] == "extract" else "*.json")))
                complete_path = directory / ("progress.json" if last["stage"] == "extract" else "analysis_progress.json")
                complete = complete_path.exists() and json.loads(complete_path.read_text()).get("complete", False)
                if complete and last["stage"] == "fit":
                    result.update(status="complete", reason="Extraction and CPU probing finished.")
                elif count <= last["completed_before"] and not complete:
                    result["reason"] = "No saved progress; stopped to avoid repeated allocations."
                else:
                    smoke_path = directory / "smoke.json"
                    smoke = json.loads(smoke_path.read_text()) if smoke_path.exists() else {}
                    if last["stage"] == "extract" and smoke.get("n") == 12 and not smoke.get("passed"):
                        result["reason"] = "Probability-reproduction gate failed."
                    else:
                        try:
                            result = submit(run, args.model, "fit" if complete else last["stage"], config, history)
                        except RuntimeError as error:
                            result["reason"] = str(error)
        write_json(directory / "controller_status.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
