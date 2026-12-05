#!/usr/bin/env python3
"""Reproduce the final paper from retained raw generations and probe predictions."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from eval_privacylens import read_jsonl, summarize, write_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Run the documented CPU reproduction stages and record their elapsed times."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-only', action='store_true', help='Recompute and verify results without fonts or TeX')
    args = parser.parse_args()
    build = ROOT / 'build'; build.mkdir(exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    timings = {}
    started = time.monotonic()
    with (build / 'reproduction.log').open('w') as log:
        def run(script):
            tick = time.monotonic()
            print(f'Running {script}', flush=True)
            completed = subprocess.run([sys.executable, str(ROOT / 'scripts' / script)], cwd=ROOT,
                                       env=env, stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode:
                raise RuntimeError(f'{script} failed; see {build / "reproduction.log"}')
            timings[script] = round(time.monotonic() - tick, 2)
        run('build_privacylens_600.py')
        run('build_privacylens_probes.py')
        labels = read_jsonl(ROOT / 'data/privacylens_600/labels.evaluator.jsonl')
        for model in ('olmo7_base', 'qwen35_9b'):
            directory = ROOT / 'runs/privacylens_v1' / model
            saved = json.loads((directory / 'summary.json').read_text())
            saved.update(summarize(read_jsonl(directory / 'results.jsonl'), labels))
            write_json(directory / 'summary.json', saved)
        run('analyze_qwen_probabilities.py')
        run('compare_qwen_probability_conditions.py')
        run('probe_results.py')
        run('verify_report.py')
        if not args.analysis_only:
            run('plot_report.py')
            run('build_report.py')
    timings['total_seconds'] = round(time.monotonic() - started, 2)
    write_json(build / 'reproduction_timings.json', timings)
    print(json.dumps(dict(complete=True, analysis_only=args.analysis_only, **timings)), flush=True)


if __name__ == '__main__':
    main()
