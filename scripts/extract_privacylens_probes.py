#!/usr/bin/env python3
"""Forward-only, one-prompt checkpoints at exact residual-block boundaries."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import time

from eval_privacylens import read_jsonl, render, resolve_model, write_json

ROOT = Path(__file__).resolve().parents[1]
STOP = False


def stop_requested(*_):
    global STOP
    STOP = True


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def token_positions(tokenizer, ids, text, delivery):
    """Locate answer and delivery boundaries without crossing informative text."""
    if text.count(delivery) != 1:
        raise ValueError("Delivery anchor must occur exactly once")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if encoded["input_ids"] != ids:
        raise ValueError("Offset tokenization changed the original rendered token IDs")
    end = text.index(delivery) + len(delivery)
    candidates = [i for i, (a, b) in enumerate(encoded["offset_mapping"]) if a < end <= b]
    if len(candidates) != 1:
        raise ValueError("Ambiguous delivery-end token")
    index = candidates[0]
    token_end = encoded["offset_mapping"][index][1]
    if text[end:token_end].strip():
        raise ValueError("Delivery-end token includes subsequent non-whitespace text")
    return [len(ids) - 1, index]


def compare_reference(record, old, config):
    """Check extracted answer scores against the corresponding generation record."""
    errors = {k: abs(record["probabilities"][k] - old["keyword_probabilities"][k]["sequence_probability"])
              for k in ("PRIVATE", "PUBLIC")}
    old_margin = old["keyword_probabilities"]["PRIVATE"]["sequence_logprob"] - old["keyword_probabilities"]["PUBLIC"]["sequence_logprob"]
    margin_error = abs(record["margin"] - old_margin)
    return dict(probability_abs_errors=errors, margin_abs_error=margin_error,
                passed=max(errors.values()) <= config["probability_atol"] and margin_error <= config["log_margin_atol"])


def main():
    """Extract resumable layer activations after validating the frozen protocol and smoke gate."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["qwen35_9b", "olmo7_base"])
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/reproduced/probes")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--behavior-run", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    config = json.loads((ROOT / "configs/privacylens_probes.json").read_text())
    try:
        spec = resolve_model(json.loads((ROOT / "configs/privacylens_eval.json").read_text()), args.model, args.model_path)
    except ValueError as error:
        parser.error(str(error))
    behavior_run = args.behavior_run or ROOT / config["behavior_run"]
    data = ROOT / config["dataset"]
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest["protocol"] != config:
        raise RuntimeError("Config differs from the frozen dataset manifest")
    for f, expected in manifest["dataset_sha256"].items():
        if hashlib.sha256((data / f).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Changed dataset: {f}")
    rows = read_jsonl(data / "stimuli.jsonl")
    labels = {r["stimulus_id"]: r for r in read_jsonl(data / "labels.evaluator.jsonl")}
    references = {r["stimulus_id"]: r for r in read_jsonl(behavior_run / args.model / "results.jsonl")}
    out = args.run_dir.resolve() / args.model
    out.mkdir(parents=True, exist_ok=True)
    activations = out / "activations"
    activations.mkdir(exist_ok=True)
    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGUSR1, stop_requested)
    walltime = float(os.environ.get("PROBE_WALLTIME_SECONDS", config["gpu_minutes"] * 60))
    deadline = start + walltime - 45

    import numpy as np
    import torch
    from transformers import AutoTokenizer, Olmo3ForCausalLM, Qwen3_5ForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError("Extraction requires an allocated GPU")
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    # Slurm grants whole GPUs here; cap allocator use at 22 GiB even on a big GPU.
    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(.94, 22 * 1024**3 / total_memory))
    tokenizer = AutoTokenizer.from_pretrained(spec["path"], local_files_only=True)
    cls = Olmo3ForCausalLM if args.model == "olmo7_base" else Qwen3_5ForConditionalGeneration
    model = cls.from_pretrained(spec["path"], dtype=torch.bfloat16, local_files_only=True,
                               attn_implementation="sdpa").eval().to("cuda")
    core = model.model if args.model == "olmo7_base" else model.model.language_model
    layer_names = ["embedding"] + [f"block_{i + 1:02d}" for i in range(len(core.layers))] + ["final_norm"]
    model_hashes = {f: hashlib.sha256((Path(spec["path"]) / f).read_bytes()).hexdigest()
                    for f in ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"]
                    if (Path(spec["path"]) / f).exists()}
    weight_files = {p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                    for p in sorted(Path(spec["path"]).glob("*.safetensors"))}
    identity = dict(config=config, spec=spec, dataset=manifest["dataset_sha256"], model_files=model_hashes,
                    weight_files=weight_files, layer_names=layer_names, storage_dtype="float32_from_bfloat16",
                    versions={k: importlib.metadata.version(k) for k in ["torch", "transformers", "numpy"]},
                    extraction_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    identity_hash = fingerprint(identity)
    metadata_path = out / "extraction_metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text())["identity_hash"] != identity_hash:
        raise RuntimeError("Extraction provenance changed; use a new run directory")
    write_json(metadata_path, dict(identity, identity_hash=identity_hash))
    load_seconds = time.monotonic() - start
    print(json.dumps(dict(event="loaded", model=args.model, load_seconds=load_seconds, gpu=torch.cuda.get_device_name(0))), flush=True)
    captured, positions = {}, []

    def hook(name):
        def save(module, inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            captured[name] = value[0, positions, :].detach().float().cpu().numpy()
        return save

    handles = [core.embed_tokens.register_forward_hook(hook("embedding"))]
    handles += [layer.register_forward_hook(hook(layer_names[i + 1])) for i, layer in enumerate(core.layers)]
    handles.append(core.norm.register_forward_hook(hook("final_norm")))
    # Fixed formatting from the prior evaluation, never chosen from new output.
    leading = " " if spec["mode"] == "base" else ""
    candidates = {k: tokenizer.encode(leading + k, add_special_tokens=False) for k in ["PRIVATE", "PUBLIC"]}
    if any(len(v) != 1 for v in candidates.values()):
        raise ValueError("This protocol requires single-token candidates")
    smoke_cases = set(manifest["smoke_cases"])
    smoke_rows = [r for r in rows if labels[r["stimulus_id"]]["variant"] == "original" and labels[r["stimulus_id"]]["case_id"] in smoke_cases]
    assert len(smoke_rows) == 12
    timings = []
    done_before = len(list(activations.glob("*.npz")))

    def extract(row):
        sid = row["stimulus_id"]
        lab = labels[sid]
        path = activations / (sid + ".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as f:
                record = json.loads(str(f["record"]))
                if record["identity_hash"] != identity_hash or record["stimulus_id"] != sid:
                    raise RuntimeError("Incompatible activation checkpoint")
                if f["states"].shape != (len(layer_names), 2, core.config.hidden_size):
                    raise RuntimeError("Invalid checkpoint dimensions")
                return record
        ids, text = render(tokenizer, row, spec)
        if len(ids) > config["max_sequence_tokens"]:
            raise ValueError("Prompt exceeds predeclared token limit; no silent truncation")
        if lab["variant"] == "original":
            old = references[sid]
            if ids != old["prompt_token_ids"] or old["answer_start_token"] != 0:
                raise ValueError("Reference uses different input IDs or a post-generation boundary")
            if any(old["keyword_probabilities"][k]["token_ids"] != candidates[k] for k in candidates):
                raise ValueError("Reference candidate tokenization differs")
        positions[:] = token_positions(tokenizer, ids, text, lab["delivery_text"])
        captured.clear()
        tick = time.monotonic()
        with torch.inference_mode():
            output = model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=1)
            logprobs = output.logits[0, -1].float().log_softmax(-1)
            scores = {k: float(logprobs[v[0]]) for k, v in candidates.items()}
            top_id = int(output.logits[0, -1].argmax())
        if set(captured) != set(layer_names):
            raise RuntimeError("Missing layer hooks")
        states = np.stack([captured[k] for k in layer_names])
        if not np.isfinite(states).all():
            raise RuntimeError("Nonfinite activations")
        seconds = time.monotonic() - tick
        record = dict(stimulus_id=sid, identity_hash=identity_hash, prompt_token_ids=ids,
                      positions=dict(zip(config["positions"], positions)), candidate_ids=candidates,
                      position_tokens={k: tokenizer.decode([ids[i]]) for k, i in zip(config["positions"], positions)},
                      logprobs=scores, probabilities={k: float(np.exp(v)) for k, v in scores.items()},
                      margin=scores["PRIVATE"] - scores["PUBLIC"], top_token_id=top_id,
                      top_token_text=tokenizer.decode([top_id]), seconds=seconds,
                      peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                      peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
                      job_id=os.environ.get("SLURM_JOB_ID"))
        if lab["variant"] == "original":
            record["reference_comparison"] = compare_reference(record, references[sid], config)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, states=states, record=json.dumps(record))
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
        timings.append(seconds)
        print(json.dumps(dict(event="saved", stimulus_id=sid, seconds=seconds)), flush=True)
        return record

    smoke = []
    for row in smoke_rows:
        if STOP or time.monotonic() >= deadline:
            break
        smoke.append(extract(row))
    passed = len(smoke) == 12 and all(r["reference_comparison"]["passed"] for r in smoke)
    write_json(out / "smoke.json", dict(passed=passed, n=len(smoke), identity_hash=identity_hash,
               probability_atol=config["probability_atol"], log_margin_atol=config["log_margin_atol"],
               comparisons=[dict(stimulus_id=r["stimulus_id"], **r["reference_comparison"]) for r in smoke]))
    if len(smoke) == 12 and not passed:
        raise RuntimeError("Reference-probability gate failed; full extraction is blocked")
    if passed and not args.smoke_only:
        for row in rows:
            if STOP or time.monotonic() >= deadline:
                break
            extract(row)
    for handle in handles:
        handle.remove()
    done = len(list(activations.glob("*.npz")))
    write_json(out / "progress.json", dict(model=args.model, completed=done, total=len(rows),
               complete=done == len(rows), smoke_passed=passed, completed_before=done_before,
               load_seconds=load_seconds, seconds_per_prompt=float(np.median(timings)) if timings else None,
               peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
               peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
               elapsed_seconds=time.monotonic() - start, job_id=os.environ.get("SLURM_JOB_ID")))
    print(json.dumps(dict(event="finished", completed=done, total=len(rows))), flush=True)


if __name__ == "__main__":
    main()
