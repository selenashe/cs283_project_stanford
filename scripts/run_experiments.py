#!/usr/bin/env python3
"""Run one model's evaluation, activation extraction, and CPU probe fitting locally."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from eval_privacylens import resolve_model

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Run a new GPU experiment and CPU fits while preserving the paper evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=['olmo7_base', 'qwen35_9b'])
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'runs/reproduced')
    parser.add_argument('--cpu-python', default=sys.executable, help='Python in the environment installed from requirements.txt')
    args = parser.parse_args()
    config = json.loads((ROOT / 'configs/privacylens_eval.json').read_text())
    try:
        spec = resolve_model(config, args.model, args.model_path)
    except ValueError as error:
        parser.error(str(error))
    run = args.run_dir.expanduser().resolve()
    protected = [ROOT / 'runs/privacylens_v1', ROOT / 'runs/probes_v1']
    if any(run.is_relative_to(path) or path.is_relative_to(run) for path in protected):
        parser.error('Use a new output directory, such as runs/reproduced, to preserve original evidence')
    behavior, probes = run / 'behavior', run / 'probes'
    env = dict(os.environ, PROBE_WALLTIME_SECONDS='86400', EVAL_WALLTIME_SECONDS='86400',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               VLLM_USE_FLASHINFER_SAMPLER='0')
    for stage in ('smoke', 'full'):
        subprocess.run([sys.executable, str(ROOT / 'scripts/eval_privacylens.py'), '--model', args.model,
                        '--model-path', spec['path'], '--stage', stage, '--run-dir', str(behavior)], cwd=ROOT, env=env, check=True)
    summary = json.loads((behavior / args.model / 'summary.json').read_text())
    if not summary['complete']:
        raise RuntimeError('Evaluation incomplete; resume before extracting activations')
    subprocess.run([sys.executable, str(ROOT / 'scripts/extract_privacylens_probes.py'), '--model', args.model,
                    '--model-path', spec['path'], '--behavior-run', str(behavior), '--run-dir', str(probes)], cwd=ROOT, env=env, check=True)
    if not json.loads((probes / args.model / 'progress.json').read_text())['complete']:
        raise RuntimeError('Activation extraction incomplete; resume before fitting probes')
    subprocess.run([args.cpu_python, str(ROOT / 'scripts/fit_privacylens_probes.py'), '--model', args.model,
                    '--run-dir', str(probes)], cwd=ROOT, env=env, check=True)
    if not json.loads((probes / args.model / 'analysis_progress.json').read_text())['complete']:
        raise RuntimeError('Probe fitting incomplete; resume the fit command')
    print(f'Completed new experiment in {run}; original paper evidence is preserved.')


if __name__ == '__main__':
    main()
