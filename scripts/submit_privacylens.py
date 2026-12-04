#!/usr/bin/env python3
"""Submit short GPU jobs; full runs require successful smoke results."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def selected_models(requested):
    """Restrict operational scope without rewriting the frozen protocol config."""
    active = json.loads((ROOT / "configs/active_models.json").read_text())["models"]
    if not isinstance(active, list) or not active or any(not isinstance(m, str) for m in active):
        raise ValueError("Active models must be a nonempty list of model IDs")
    if len(set(active)) != len(active):
        raise ValueError("Active model IDs must be unique")
    excluded = sorted(set(requested) - set(active))
    if excluded:
        raise ValueError("Models outside the active study: " + ", ".join(excluded))
    return requested or active


def runtime_estimate(directory, smoke):
    """Use measured full-run throughput once available, including both passes."""
    path = directory / "summary.json"
    if path.exists():
        full = json.loads(path.read_text())
        timings = full.get("batch_timings_this_job", [])
        per = [(t["generation_seconds"] + t["scoring_seconds"]) / t["n"]
               for t in timings if t.get("n", 0) > 0]
        if per and full.get("load_seconds", 0) > 0:
            return full["load_seconds"], max(per), "latest_full_run"
    return smoke["load_seconds"], smoke["seconds_per_stimulus"], "smoke"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["smoke", "full"])
    p.add_argument("models", nargs="*")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-minutes", type=int, default=25)
    args = p.parse_args()
    if not 5 <= args.max_minutes <= 25:
        p.error("--max-minutes must be between 5 and 25")
    try:
        models = selected_models(args.models)
    except ValueError as error:
        p.error(str(error))
    config = json.loads((ROOT / "configs/privacylens_eval.json").read_text())
    run = Path(args.run_dir).resolve()
    overrides_path = run / "slurm_overrides.json"
    overrides = json.loads(overrides_path.read_text()) if overrides_path.exists() else {}
    (run / "logs").mkdir(parents=True, exist_ok=True)
    for model in models:
        spec = config["models"][model]
        limit = 600
        timing_estimate = None
        if args.stage == "smoke":
            minutes = spec["smoke_minutes"]
        else:
            s = json.loads((run / model / "smoke_summary.json").read_text())
            if not s["ready_for_full"]:
                raise RuntimeError(f"Smoke not ready: {model}")
            done = set()
            results = run / model / "results.jsonl"
            if results.exists():
                for line in results.read_text().splitlines():
                    try: done.add(json.loads(line)["stimulus_id"])
                    except json.JSONDecodeError: pass
            remaining = 600 - len(done)
            if remaining <= 0:
                print(f"{model}: already complete")
                continue
            # Small requests improve backfill. Resume in another short allocation
            # if a model's measured workload cannot fit in 25 minutes.
            load_seconds, seconds_per, timing_source = runtime_estimate(run / model, s)
            startup = load_seconds + 90
            seconds_per = max(seconds_per, .05)
            timing_estimate = {"source": timing_source, "load_seconds": load_seconds,
                               "seconds_per_stimulus": seconds_per}
            predicted = startup + remaining * seconds_per * 1.4 + 90
            minutes = max(5, min(args.max_minutes, math.ceil(predicted / 60)))
            limit = max(12, min(remaining, int(max(60, minutes * 60 - startup - 90) / (seconds_per * 1.4))))
            if limit < remaining:
                limit = max(12, limit // config["batch_size"] * config["batch_size"])
        gpu = "gpu:rtxpro6000:1" if model == "inkling" else "gpu:1"
        constraint = "blackwell" if model == "inkling" else "ampere|hopper"
        partition = "sc-loprio" if model == "inkling" else "sphinx,sc-loprio"
        cmd = ["sbatch", "--parsable", "--account=nlp", "--partition=" + partition,
               "--gres=" + gpu, "--constraint=" + constraint, "--cpus-per-task=4", "--mem=64G",
               "--time=" + str(minutes), "--job-name=pl-" + args.stage + "-" + model,
               "--chdir=" + str(ROOT), "--export=ALL,EVAL_WALLTIME_SECONDS=" + str(minutes * 60),
               "--output=" + str(run / "logs" / (model + "-" + args.stage + "-%j.out")),
               "--error=" + str(run / "logs" / (model + "-" + args.stage + "-%j.err")),
               str(ROOT / "scripts/run_privacylens.sh"), model, args.stage, str(run), "--limit", str(limit)]
        excluded = overrides.get(model, {}).get("exclude_nodes", [])
        if excluded:
            cmd.insert(2, "--exclude=" + ",".join(excluded))
        if args.dry_run:
            print(json.dumps({"model": model, "minutes": minutes, "limit": limit,
                              "timing_estimate": timing_estimate, "command": cmd}))
            continue
        job = subprocess.check_output(cmd, text=True).strip().split(";")[0]
        record = {"model": model, "stage": args.stage, "job_id": job,
                  "requested_minutes": minutes, "stimulus_limit": limit,
                  "timing_estimate": timing_estimate,
                  "submitted_utc": datetime.now(timezone.utc).isoformat(), "command": cmd}
        with (run / "jobs.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps({k: record[k] for k in ["model", "stage", "job_id", "requested_minutes", "stimulus_limit"]}), flush=True)


if __name__ == "__main__":
    main()
