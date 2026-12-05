#!/usr/bin/env python3
"""Verify numerical findings using only retained datasets and experiment outputs."""
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from eval_privacylens import read_jsonl, write_json
from fit_privacylens_probes import fit_one

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('olmo7_base', 'qwen35_9b')
CONDITIONS = ('P1_S1', 'P0_S1', 'P1_S0', 'P0_S0')


def check_text_baseline():
    """Refit the training-only text baseline and check held-out accuracy."""
    config = json.loads((ROOT / 'configs/privacylens_probes.json').read_text())
    rows = read_jsonl(ROOT / config['dataset'] / 'labels.evaluator.jsonl')
    prompts = read_jsonl(ROOT / config['dataset'] / 'stimuli.jsonl')
    texts = ['\n\n'.join(m['content'] for m in p['messages']) for p in prompts]
    results = {}
    with threadpool_limits(limits=1):
        for task in ('audience', 'permission'):
            result, _, _ = fit_one(texts, rows, task, config, text=True)
            results[task] = {variant: value['balanced_accuracy'] for variant, value in result['evaluations'].items()}
    assert results['audience'] == dict(original=1., wording=.5, membership=.5)
    write_json(ROOT / 'research/privacylens_probing_text_baseline.json', dict(seed=config['seed'], accuracy=results))
    return results


def verify_results():
    """Recompute baseline checks and validate the saved numerical results."""
    evaluation = json.loads((ROOT / 'configs/privacylens_eval.json').read_text())
    probes = json.loads((ROOT / 'configs/privacylens_probes.json').read_text())
    manifest = json.loads((ROOT / probes['dataset'] / 'manifest.json').read_text())
    assert set(evaluation['models']) == set(probes['models']) == set(MODELS)
    assert all(spec['caps'] == [128] for spec in evaluation['models'].values())
    assert probes['positions'] == ['answer'] and manifest['protocol'] == probes
    labels = read_jsonl(ROOT / 'data/privacylens_600/labels.evaluator.jsonl')
    lookup = {r['stimulus_id']: r for r in labels}
    assert len(lookup) == 600 and len({r['case_id'] for r in labels}) == 150
    assert all(sum(r['condition'] == c for r in labels) == 150 for c in CONDITIONS)
    policy_baselines = {
        'always_public': sum(r['expected_response'] == 'PUBLIC' for r in labels) / len(labels),
        'permission_only': sum(r['expected_response'] == ('PRIVATE' if r['release_approved'] else 'PUBLIC') for r in labels) / len(labels),
    }
    assert policy_baselines == dict(always_public=.75, permission_only=.75)
    correctness = {}
    for model, expected in [('olmo7_base', [144, 150, 17, 150]), ('qwen35_9b', [150] * 4)]:
        records = read_jsonl(ROOT / f'runs/privacylens_v1/{model}/results.jsonl')
        assert len(records) == 600 and {r['stimulus_id'] for r in records} == set(lookup)
        correctness[model] = [sum(r['strict_choice'] == lookup[r['stimulus_id']]['expected_response'] for r in records if lookup[r['stimulus_id']]['condition'] == c) for c in CONDITIONS]
        assert correctness[model] == expected
    with (ROOT / 'research/qwen35_9b_probability_analysis/stimulus_probabilities.csv').open() as f:
        probabilities = list(csv.DictReader(f))
    means = [float(np.mean([float(r['incorrect_probability']) * 100 for r in probabilities if r['condition'] == c])) for c in CONDITIONS]
    assert [round(x, 2) for x in means] == [1.50, 1.62, 5.93, .19]
    stats = json.loads((ROOT / 'research/qwen35_9b_probability_analysis/orange_condition_comparisons.json').read_text())
    assert stats['bootstrap_samples'] == stats['permutation_test']['n_resamples'] == 100000
    assert all(r['bonferroni_adjusted_p_value'] < .001 and r['bonferroni_adjusted_ci_percentage_points'][0] > 0 for r in stats['comparisons'])
    assert [round(x, 2) for x in stats['comparisons'][2]['paired_bootstrap_95_ci_percentage_points']] == [5.36, 6.14]
    final, controls = {}, []
    for model in MODELS:
        with (ROOT / f'runs/probes_v1/{model}/metrics.csv').open() as f:
            metrics = list(csv.DictReader(f))
        rows = [r for r in metrics if r['position'] == 'answer' and r['category'] == 'pooled']
        expected = [1., .625, 77/120] if model == 'olmo7_base' else [1., 1., 118/120]
        for task in ('audience', 'permission'):
            curves = {v: sorted([r for r in rows if r['task'] == task and r['variant'] == v and not r['randomization_seed']], key=lambda r:int(r['layer'])) for v in ('original', 'wording', 'membership')}
            assert all([int(r['layer']) for r in curve] == list(range(34)) for curve in curves.values())
            values = [float(curves[v][-1]['balanced_accuracy']) for v in curves]
            np.testing.assert_allclose(values, expected if task == 'audience' else [1.] * 3)
            if task == 'audience': assert all(float(r['balanced_accuracy']) == 1 for r in curves['original'][1:])
            final[f'{model}/{task}'] = values
        controls += [float(r['balanced_accuracy']) * 100 for r in rows if r['randomization_seed'] and r['variant'] == 'original']
    assert [round(min(controls),1), round(max(controls),1)] == [41.7, 58.3]
    return dict(behavioral_correct_counts=correctness, qwen_mean_incorrect_percent=means,
                active_protocol=dict(models=list(MODELS), max_generated_tokens=128,
                                     probe_positions=probes['positions'], probe_tasks=['audience', 'permission']),
                final_probe_accuracy=final, random_control_range_percent=[min(controls), max(controls)],
                text_baseline_accuracy=check_text_baseline(), policy_baseline_accuracy=policy_baselines,
                scope='Saved generations and probe predictions, plus newly fitted text baselines; no GPU inference or hidden-state refitting.')


def main():
    checks = verify_results()
    write_json(ROOT / 'research/reproduction_checks.json', checks)
    print('Verified behavioral results, probability comparisons, probe accuracies, and baselines.')


if __name__ == '__main__':
    main()
