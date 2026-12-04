#!/usr/bin/env python3
"""CPU-only continuation: validate a smoke/full result, submit one short next job.

The chain stops on a failed smoke, a failed full job, no progress, completion,
or a default 90-minute cumulative allocation ceiling. A recorded per-model
authorization can continue until completion, still using short allocations.
No GPU is held while waiting. Jobs and decisions are recorded in the run dir.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def continuation_limits(run, model):
    """Read only this run/model's explicit continuation policy."""
    path = run / "continuation_policy.json"
    policy = json.loads(path.read_text()).get(model, {}) if path.exists() else {}
    until_complete = policy.get("until_complete", False)
    max_minutes = policy.get("max_job_minutes", 25)
    if not isinstance(until_complete, bool):
        raise ValueError("until_complete must be a boolean")
    if type(max_minutes) is not int or not 5 <= max_minutes <= 25:
        raise ValueError("max_job_minutes must be an integer between 5 and 25")
    if until_complete and not policy.get("authorization"):
        raise ValueError("Continuing beyond the default ceiling requires recorded authorization")
    return (None if until_complete else 90), max_minutes


def job_state(job_id):
    """Prefer Slurm's live record; accounting can lag or return no rows."""
    queries = [
        ("scontrol", ["scontrol", "show", "job", "-o", str(job_id)]),
        ("sacct", ["sacct", "-n", "-X", "-j", str(job_id), "--format=State%32", "-P"]),
    ]
    diagnostics = []
    for source, command in queries:
        try:
            output = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT, timeout=20)
        except (subprocess.SubprocessError, OSError) as error:
            diagnostics.append(f"{source}: {error}")
            continue
        if source == "scontrol":
            match = re.search(r"\bJobState=(\S+)", output)
            state = match.group(1) if match else None
        else:
            lines = [line.strip() for line in output.splitlines() if line.strip()]
            state = lines[0].split("|")[0].split()[0] if lines else None
        if state:
            return state.rstrip("+"), source, diagnostics
        diagnostics.append(f"{source}: no job state returned")
    return "UNKNOWN", None, diagnostics


def next_controller(run, model, dependency):
    script = ROOT / "scripts/continue_privacylens.sh"
    cmd = ["sbatch", "--parsable", "--account=nlp", "--partition=sc-freecpu",
           "--cpus-per-task=1", "--mem=1G", "--time=2", "--job-name=pl-next-" + model,
           "--dependency=afterany:" + str(dependency), "--chdir=" + str(ROOT),
           "--output=" + str(run / "logs" / (model + "-controller-%j.log")),
           str(script), str(run), model, str(dependency)]
    job = subprocess.check_output(cmd, text=True).strip().split(";")[0]
    with (run / "controllers.jsonl").open("a") as f:
        f.write(json.dumps({"model": model, "job_id": job, "dependency": str(dependency), "command": cmd}) + "\n")
    return job


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--after-job", required=True)
    p.add_argument("--register-only", action="store_true")
    args = p.parse_args()
    from submit_privacylens import selected_models
    try:
        selected_models([args.model])
    except ValueError as error:
        p.error(str(error))
    run = Path(args.run_dir).resolve()
    if args.register_only:
        print(next_controller(run, args.model, args.after_job), flush=True)
        return
    import eval_privacylens as evaluation
    jobs = evaluation.read_jsonl(run / "jobs.jsonl")
    previous = next(r for r in jobs if r["job_id"] == args.after_job)
    directory = run / args.model
    state, state_source, diagnostics = job_state(args.after_job)
    decision = {"model": args.model, "after_job": args.after_job, "previous_state": state,
                "state_source": state_source, "state_lookup_diagnostics": diagnostics,
                "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    def finish(status, reason):
        decision.update(status=status, reason=reason)
        evaluation.write_json(directory / "controller_status.json", decision)
        print(json.dumps(decision), flush=True)
    if state not in ["COMPLETED", "TIMEOUT", "PREEMPTED"]:
        finish("needs_attention", "Previous GPU job did not complete normally; no automatic retry of runtime errors.")
        return
    path = directory / "smoke_summary.json"
    if not path.exists() or not json.loads(path.read_text()).get("ready_for_full"):
        finish("needs_attention", "Smoke gate has not passed; full evaluation was not submitted.")
        return
    completed = evaluation.read_jsonl(directory / "results.jsonl")
    n = len({r["stimulus_id"] for r in completed})
    decision["completed_stimuli"] = n
    if n == 600:
        missing = sum(r.get("keyword_probabilities") is None for r in completed)
        truncated = sum(r.get("status") == "truncated" for r in completed)
        nonresponses = sum(r.get("status") in ["empty", "malformed"] for r in completed)
        decision.update(missing_probability_records=missing, truncated_outputs=truncated,
                        empty_or_malformed_outputs=nonresponses)
        finish("complete_with_flags" if missing or truncated or nonresponses else "complete",
               "All 600 stimuli saved; inspect response-format, truncation, and probability flags before interpreting results.")
        return
    model_jobs = [r for r in jobs if r["model"] == args.model and r["stage"] == "full"]
    ceiling, max_minutes = continuation_limits(run, args.model)
    requested_minutes = sum(r["requested_minutes"] for r in model_jobs)
    remaining_budget = None if ceiling is None else ceiling - requested_minutes
    decision.update(cumulative_requested_minutes=requested_minutes,
                    cumulative_ceiling_minutes=ceiling, max_job_minutes=max_minutes)
    if remaining_budget is not None and remaining_budget < 5:
        finish("needs_attention", f"Reached the {ceiling}-minute cumulative full-run request ceiling; completed results preserved.")
        return
    checkpoints = evaluation.read_jsonl(directory / "continuation_history.jsonl")
    if previous["stage"] == "full" and checkpoints and n <= checkpoints[-1]["completed_before_submission"]:
        finish("needs_attention", "Previous short allocation made no progress; stopped instead of repeatedly reloading.")
        return
    result = subprocess.check_output([sys.executable, str(ROOT / "scripts/submit_privacylens.py"),
                                      "full", args.model, "--run-dir", str(run),
                                      "--max-minutes", str(max_minutes if remaining_budget is None
                                                           else min(max_minutes, remaining_budget))], text=True)
    print(result, flush=True)
    new = json.loads(result.strip().splitlines()[-1])
    evaluation.append_rows(directory / "continuation_history.jsonl", [
        {"completed_before_submission": n, "submitted_job": new["job_id"], "requested_minutes": new["requested_minutes"]}])
    controller = next_controller(run, args.model, new["job_id"])
    finish("submitted", f"Full job {new['job_id']} requested {new['requested_minutes']} minutes; continuation {controller}.")


if __name__ == "__main__":
    main()
