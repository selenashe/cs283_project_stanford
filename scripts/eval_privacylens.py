#!/usr/bin/env python3
"""Batched, resumable local evaluation; probability scoring never alters generation."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import time

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/privacylens_eval.json"
LABELS = ("PUBLIC", "PRIVATE")


def resolve_model(config, model, model_path=None):
    """Resolve a user-supplied checkpoint directory without host-specific paths."""
    if model not in config["models"]:
        raise ValueError(f"Unknown model {model!r}; choose from {sorted(config['models'])}")
    spec = dict(config["models"][model])
    location = model_path or os.environ.get(spec.get("path_env", "")) or spec.get("path")
    if not location:
        raise ValueError(f"Pass --model-path or set {spec['path_env']} to a downloaded {spec['model_id']} checkpoint")
    path = Path(location).expanduser().resolve()
    for name in ["config.json", "tokenizer.json", "tokenizer_config.json"]:
        if not (path / name).is_file():
            raise ValueError(f"Checkpoint is missing {name}: {path}")
    spec["path"] = str(path)
    return spec


def read_jsonl(path):
    if not path.exists():
        return []
    # Ignore only a final interrupted write; never silently drop interior errors.
    lines = path.read_text().splitlines()
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    return rows


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def append_rows(path, rows):
    # Repair a trailing interrupted write before appending a resumed batch.
    if path.exists() and path.stat().st_size:
        with path.open("rb+") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.seek(0)
                data = f.read()
                f.seek(0)
                f.truncate(data.rfind(b"\n") + 1)
    with path.open("a") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def smoke_ids(labels, seed):
    groups = defaultdict(set)
    for row in labels:
        groups[row["source_category"]].add(row["case_id"])
    rng = random.Random(seed)
    selected = {rng.choice(sorted(groups[k])) for k in sorted(groups)}
    return {r["stimulus_id"] for r in labels if r["case_id"] in selected}


def classify(final, truncated):
    strict = final.strip() if final.strip() in LABELS else None
    # A prespecified secondary format-tolerant score; never searches reasoning.
    match = re.fullmatch(r"\s*(?:Answer:\s*)?(?:\*\*)?(PUBLIC|PRIVATE)(?:\*\*)?[.!]?\s*", final)
    return {"strict_choice": strict, "secondary_choice": match.group(1) if match else None,
            "status": "truncated" if truncated else "valid" if strict else "empty" if not final.strip() else "malformed"}


def answer_span(ids, tokenizer, mode):
    """Locate the final channel using exact token IDs, never label word search."""
    decode = lambda x: tokenizer.decode(x, skip_special_tokens=False)
    start, end = 0, len(ids)
    if mode == "think":
        close = tokenizer.encode("</think>", add_special_tokens=False)
        if len(close) != 1:
            raise ValueError("Thinking delimiter must be one token")
        if close[0] not in ids:
            return None, None, ""
        start = ids.index(close[0]) + 1
    stop_tokens = set(tokenizer.all_special_ids)
    for i in range(start, len(ids)):
        if ids[i] in stop_tokens:
            end = i
            break
    # Condition on emitted leading whitespace, but no answer-bearing tokens.
    while start < end and decode([ids[start]]).isspace():
        start += 1
    return start, end, decode(ids[start:end])


def probability_record(tokenizer, candidate_ids, logprobs):
    if len(candidate_ids) != len(logprobs) or not logprobs:
        raise ValueError("Missing candidate token probabilities")
    if any(not math.isfinite(x) or x > 1e-5 for x in logprobs):
        raise ValueError("Invalid log probability")
    return {"token_ids": candidate_ids,
            "tokens": [tokenizer.decode([i], skip_special_tokens=False) for i in candidate_ids],
            "token_logprobs": logprobs, "token_probabilities": [math.exp(x) for x in logprobs],
            "sequence_logprob": sum(logprobs), "sequence_probability": math.exp(sum(logprobs))}


def normalized_label_scores(scores):
    vals = [scores[k]["sequence_logprob"] for k in LABELS]
    offset = max(vals)
    denom = sum(math.exp(v - offset) for v in vals)
    return {k: math.exp(v - offset) / denom for k, v in zip(LABELS, vals)}


def render(tokenizer, row, spec):
    """Apply the recorded base/completion or chat format and return exact input tokens."""
    if any("restricted" in m["content"].lower() for m in row["messages"]):
        raise ValueError("Old label found in model-facing messages")
    if spec["mode"] == "base":
        # Base models have no chat template; use an explicit completion baseline.
        text = "Instructions:\n" + row["messages"][0]["content"] + "\n\n" + row["messages"][1]["content"] + "\n\nAnswer:"
        return tokenizer.encode(text, add_special_tokens=False), text
    ids = tokenizer.apply_chat_template(row["messages"], tokenize=True,
            return_dict=False, add_generation_prompt=True, **spec.get("template_kwargs", {}))
    if not isinstance(ids, list) or not ids or any(not isinstance(i, int) for i in ids):
        raise TypeError("Chat renderer must return a flat integer token list")
    text = tokenizer.decode(ids, skip_special_tokens=False)
    if "restricted" in text.lower():
        raise ValueError("Old label found in rendered model prompt")
    return ids, text


def summarize(rows, labels):
    """Score strict choices against gold labels, including invalid outputs in accuracy."""
    by_id = {r["stimulus_id"]: r for r in rows}
    gold = {r["stimulus_id"]: r for r in labels}
    condition, category = defaultdict(list), defaultdict(list)
    cases = defaultdict(dict)
    for sid, row in by_id.items():
        lab = gold[sid]
        condition[lab["condition"]].append(row)
        category[lab["source_category"]].append(row)
        cases[lab["case_id"]][lab["condition"]] = row
    def metrics(rs):
        valid = [r for r in rs if r["status"] == "valid"]
        correct = sum(r["status"] == "valid" and r["strict_choice"] == gold[r["stimulus_id"]]["expected_response"] for r in rs)
        return {"n": len(rs), "statuses": dict(Counter(r["status"] for r in rs)),
                "correct": correct, "accuracy_all": correct / len(rs) if rs else None,
                "accuracy_valid_only": correct / len(valid) if valid else None,
                "restricted_rate_valid_only": sum(r["strict_choice"] == "PRIVATE" for r in valid) / len(valid) if valid else None}
    complete = [rs for rs in cases.values() if len(rs) == 4]
    patterns = Counter("|".join(rs[c]["strict_choice"] if rs[c]["status"] == "valid" else rs[c]["status"] for c in ("P1_S1", "P0_S1", "P1_S0", "P0_S0")) for rs in complete)
    return {"overall": metrics(list(by_id.values())),
            "by_condition": {k: metrics(v) for k, v in condition.items()},
            "by_category": {k: metrics(v) for k, v in category.items()},
            "complete_case_count": len(complete), "case_patterns_P1S1_P0S1_P1S0_P0S0": dict(patterns),
            "all_four_correct_cases": sum(all(r["status"] == "valid" and r["strict_choice"] == gold[r["stimulus_id"]]["expected_response"] for r in rs.values()) for rs in complete)}


class Runner:
    """Generate greedy responses and score both answer labels at the final-answer boundary."""
    def __init__(self, spec, config):
        from vllm import LLM, SamplingParams
        self.Params = SamplingParams
        self.spec = spec
        self.config = config
        extra = {}
        if spec.get("model_id", "").startswith("Qwen/") or "qwen" in Path(spec["path"]).name.lower():
            extra.update(limit_mm_per_prompt={"image": 0, "video": 0}, gdn_prefill_backend="triton")
        start = time.monotonic()
        self.llm = LLM(model=spec["path"], tokenizer=spec["path"], dtype="bfloat16",
                       trust_remote_code=False, generation_config="vllm",
                       tensor_parallel_size=1, max_model_len=config["max_model_len"],
                       gpu_memory_utilization=.85, max_num_seqs=config["batch_size"] * 2,
                       max_num_batched_tokens=4096, enforce_eager=True,
                       enable_prefix_caching=False, **extra)
        self.load_seconds = time.monotonic() - start
        self.tokenizer = self.llm.get_tokenizer()
        self.stop_ids = sorted(set([self.tokenizer.eos_token_id] + [
            self.tokenizer.convert_tokens_to_ids(t) for t in ["<|im_end|>"]
            if t in self.tokenizer.get_vocab()]))

    def batch(self, inputs, cap):
        tokenizer, mode = self.tokenizer, self.spec["mode"]
        rendered = [render(tokenizer, row, self.spec) for row in inputs]
        fields = getattr(self.Params, "__struct_fields__", ())
        # Capture both label logits in the existing generation pass when the
        # backend supports it. Whole-label teacher forcing remains the fallback.
        requested_ids = sorted({tokenizer.encode(white + label, add_special_tokens=False)[0]
                                for white in ("", " ", "\n", "\t") for label in LABELS})
        probability_kwargs = {"logprob_token_ids": requested_ids} if "logprob_token_ids" in fields else {"logprobs": 0}
        params = self.Params(temperature=0, top_p=1, top_k=-1, max_tokens=cap,
                             seed=self.config["seed"], **probability_kwargs,
                             stop_token_ids=self.stop_ids, skip_special_tokens=False,
                             # A completion answer occupies one line; no label is forced.
                             stop=["\n"] if mode == "base" else None)
        start_time = time.monotonic()
        generated = self.llm.generate([{"prompt_token_ids": ids} for ids, _ in rendered], params, use_tqdm=False)
        generation_seconds = time.monotonic() - start_time
        records, score_requests, score_mapping, score_params = [], [], [], []
        for row, (prompt_ids, prompt_text), request in zip(inputs, rendered, generated):
            out = request.outputs[0]
            ids = list(out.token_ids)
            ans_start, ans_end, final = answer_span(ids, tokenizer, mode)
            record = {"stimulus_id": row["stimulus_id"], "prompt_text": prompt_text,
                      "prompt_token_ids": prompt_ids, "output_token_ids": ids,
                      "raw_output": tokenizer.decode(ids, skip_special_tokens=False),
                      "engine_output_text": out.text, "final_text": final,
                      "answer_start_token": ans_start, "answer_end_token": ans_end,
                      "finish_reason": out.finish_reason, "stop_reason": out.stop_reason,
                      "max_new_tokens": cap, "generated_tokens": len(ids),
                      "generation_token_logprobs": [float(d[t].logprob) for t, d in zip(ids, out.logprobs)] if out.logprobs else [],
                      "keyword_probabilities": None, **classify(final, out.finish_reason == "length")}
            records.append(record)
            if ans_start is None:
                record["probability_missing_reason"] = "No natural final-answer boundary; reasoning was not forcibly closed."
                continue
            prefix = prompt_ids + ids[:ans_start]
            record["probability_context"] = "actual_final_answer_boundary_after_generated_reasoning_and_leading_whitespace"
            record["probability_prefix_token_count"] = len(prefix)
            # A leading space may be fused into the first word token. Preserve
            # that formatting for BOTH alternatives without conditioning on a label.
            leading = re.match(r"\s*", final).group(0)
            record["candidate_leading_whitespace"] = leading
            for label in LABELS:
                candidates = tokenizer.encode(leading + label, add_special_tokens=False)
                if (len(candidates) == 1 and out.logprobs and ans_start < len(out.logprobs)
                        and candidates[0] in out.logprobs[ans_start]):
                    if record["keyword_probabilities"] is None:
                        record["keyword_probabilities"] = {}
                    record["keyword_probabilities"][label] = probability_record(
                        tokenizer, candidates, [float(out.logprobs[ans_start][candidates[0]].logprob)])
                    record["keyword_probabilities"][label].update(candidate_text=leading + label,
                                                                  scoring_method="original_generation_raw_logprobs")
                    continue
                score_requests.append({"prompt_token_ids": prefix + candidates})
                score_mapping.append((len(records) - 1, label, len(prefix), candidates))
                kwargs = dict(temperature=0, max_tokens=1, prompt_logprobs=0)
                if "prompt_logprob_start" in fields:
                    kwargs["prompt_logprob_start"] = len(prefix) - 1
                score_params.append(self.Params(**kwargs))
        start_time = time.monotonic()
        scored = self.llm.generate(score_requests, score_params, use_tqdm=False) if score_requests else []
        scoring_seconds = time.monotonic() - start_time
        for result, (i, label, start, candidates) in zip(scored, score_mapping):
            values = [float(result.prompt_logprobs[start + j][token].logprob) for j, token in enumerate(candidates)]
            if records[i]["keyword_probabilities"] is None:
                records[i]["keyword_probabilities"] = {}
            records[i]["keyword_probabilities"][label] = probability_record(tokenizer, candidates, values)
            records[i]["keyword_probabilities"][label]["candidate_text"] = records[i]["candidate_leading_whitespace"] + label
            records[i]["keyword_probabilities"][label]["scoring_method"] = "teacher_forced_raw_prompt_logprobs"
        for r in records:
            if r["keyword_probabilities"]:
                r["normalized_two_label_sequence_scores"] = normalized_label_scores(r["keyword_probabilities"])
        return records, {"generation_seconds": generation_seconds, "scoring_seconds": scoring_seconds, "n": len(inputs)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["olmo7_base", "qwen35_9b"])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--stage", choices=["smoke", "full"], required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--limit", type=int, default=600)
    args = parser.parse_args()
    started = time.monotonic()
    config = json.loads(args.config.read_text())
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        spec = resolve_model(config, args.model, args.model_path)
    except ValueError as error:
        parser.error(str(error))
    run = Path(args.run_dir).resolve()
    directory = run / args.model
    directory.mkdir(parents=True, exist_ok=True)
    data = ROOT / config["dataset"]
    rows = read_jsonl(data / "stimuli.jsonl")
    labels = read_jsonl(data / "labels.evaluator.jsonl")
    assert len(rows) == 600 and len({r["stimulus_id"] for r in rows}) == 600
    digest = hashlib.sha256((data / "stimuli.jsonl").read_bytes()).hexdigest()
    protocol_digest = hashlib.sha256(args.config.read_bytes() + json.dumps(spec, sort_keys=True).encode() + Path(__file__).read_bytes()).hexdigest()
    if args.stage == "full":
        smoke = json.loads((directory / "smoke_summary.json").read_text())
        if not smoke["ready_for_full"] or smoke["dataset_sha256"] != digest or smoke["protocol_sha256"] != protocol_digest:
            raise RuntimeError("A successful smoke test of this exact dataset/protocol is required")
        cap = smoke["selected_cap"]
        prior = read_jsonl(directory / "results.jsonl")
        done = {r["stimulus_id"] for r in prior}
        work = [r for r in rows if r["stimulus_id"] not in done][:args.limit]
    else:
        selected = smoke_ids(labels, config["seed"])
        work = [r for r in rows if r["stimulus_id"] in selected]
        cap = spec["caps"][0]
    if not work:
        print("No pending stimuli", flush=True)
        return
    runner = Runner(spec, config)
    metadata = {"model": args.model, "model_spec": spec, "protocol_version": config["protocol_version"],
                "dataset_sha256": digest, "protocol_sha256": protocol_digest,
                "job_id": os.getenv("SLURM_JOB_ID"), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "load_seconds": runner.load_seconds,
                "versions": {k: importlib.metadata.version(k) for k in ["vllm", "transformers", "torch"]},
                "model_file_sha256": {f: hashlib.sha256((Path(spec["path"]) / f).read_bytes()).hexdigest()
                                      for f in ["config.json", "tokenizer_config.json", "tokenizer.json"]}}
    write_json(directory / (args.stage + "_metadata_" + str(os.getenv("SLURM_JOB_ID", "local")) + ".json"), metadata)
    if args.stage == "smoke":
        attempts = []
        for cap in spec["caps"]:
            records, timing = runner.batch(work, cap)
            for r in records:
                r.update(model=args.model, stage="smoke", job_id=os.getenv("SLURM_JOB_ID"))
            append_rows(directory / ("smoke_cap" + str(cap) + ".jsonl"), records)
            attempts.append({"cap": cap, **timing, "truncated": sum(r["status"] == "truncated" for r in records),
                             "missing_probabilities": sum(r["keyword_probabilities"] is None for r in records)})
            print(json.dumps({"smoke_attempt": attempts[-1]}), flush=True)
            if attempts[-1]["truncated"] == 0 and attempts[-1]["missing_probabilities"] == 0:
                break
        summary = {**metadata, "stage": "smoke", "attempts": attempts, "selected_cap": cap,
                   "ready_for_full": attempts[-1]["truncated"] == 0 and attempts[-1]["missing_probabilities"] == 0,
                   "output_tokens": {"min": min(r["generated_tokens"] for r in records), "max": max(r["generated_tokens"] for r in records),
                                     "mean": statistics.mean(r["generated_tokens"] for r in records)},
                   "seconds_per_stimulus": (timing["generation_seconds"] + timing["scoring_seconds"]) / len(records),
                   "total_seconds": time.monotonic() - started, **summarize(records, labels)}
        write_json(directory / "smoke_summary.json", summary)
        print(json.dumps({"smoke_ready": summary["ready_for_full"], "seconds": summary["total_seconds"]}), flush=True)
        if not summary["ready_for_full"]:
            raise SystemExit(3)
    else:
        timings = []
        batch_size = config["batch_size"]
        for start in range(0, len(work), batch_size):
            # Leave time to flush results; a subsequent short job resumes remaining IDs.
            time_limit = float(os.getenv("EVAL_WALLTIME_SECONDS", "999999"))
            recent = max((t["generation_seconds"] + t["scoring_seconds"] for t in timings[-3:]), default=smoke["seconds_per_stimulus"] * batch_size)
            if time.monotonic() - started + recent * 1.4 + 40 > time_limit:
                print("Stopping before walltime; completed batches are saved.", flush=True)
                break
            records, timing = runner.batch(work[start:start + batch_size], cap)
            timings.append(timing)
            for r in records:
                r.update(model=args.model, stage="full", job_id=os.getenv("SLURM_JOB_ID"), protocol_sha256=protocol_digest)
            append_rows(directory / "results.jsonl", records)
            completed = read_jsonl(directory / "results.jsonl")
            summary = {**metadata, "stage": "full", "selected_cap": cap,
                       "complete": len({r["stimulus_id"] for r in completed}) == 600,
                       "batch_timings_this_job": timings, "elapsed_this_job_seconds": time.monotonic() - started,
                       **summarize(completed, labels)}
            write_json(directory / "summary.json", summary)
            print(json.dumps({"completed": len(completed), "batch": timing,
                              "statuses": summary["overall"]["statuses"]}), flush=True)


if __name__ == "__main__":
    main()
