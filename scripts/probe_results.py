#!/usr/bin/env python3
"""Recompute report accuracy and uncertainty from portable saved probe predictions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from eval_privacylens import read_jsonl, write_json
from fit_privacylens_probes import evaluate, random_labels, target

ROOT = Path(__file__).resolve().parents[1]
TASKS = ('permission', 'audience')


def export_fits(directory):
    """Publish only the two reported tasks at the answer position, plus text baselines."""
    results = [json.loads(p.read_text()) for p in sorted((directory / 'fits').glob('*.json'))]
    selected = [r for r in results if r['task'] in TASKS and r.get('position', 'text') in ('answer', 'text')]
    if len(selected) != 106:
        raise ValueError(f'Expected 104 layer/control fits and two text baselines; found {len(selected)}')
    (directory / 'reported_predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in selected))


def recompute_metrics(directory):
    """Recompute every accuracy/interval from predictions; reject mismatched labels or IDs."""
    config = json.loads((ROOT / 'configs/privacylens_probes.json').read_text())
    labels = read_jsonl(ROOT / config['dataset'] / 'labels.evaluator.jsonl')
    lookup = {r['stimulus_id']: r for r in labels}
    results = read_jsonl(directory / 'reported_predictions.jsonl')
    if len(results) != 106:
        raise ValueError('The report needs 106 saved prediction records per model')
    table, diagnostics, baselines = [], {}, {}
    identities = set()
    for result in results:
        task, seed = result['task'], result['randomization_seed']
        position, layer = result.get('position', 'text'), result.get('layer', 'text')
        if task not in TASKS or position not in ('answer', 'text'):
            raise ValueError('Prediction bundle includes an unreported task/position')
        identity = (task, seed, position, layer)
        if identity in identities:
            raise ValueError(f'Duplicate probe: {identity}')
        identities.add(identity)
        truth = (np.array([target(r, task) for r in labels]) if seed is None
                 else random_labels(labels, task, seed))
        expected = dict(zip(lookup, truth))
        distributions, variant_values = {}, {}
        for variant, old in result['evaluations'].items():
            predictions = old['predictions']
            ids = [r['stimulus_id'] for r in predictions]
            wanted = {r['stimulus_id'] for r in labels if r['variant'] == variant and r['split'] == 'test'}
            if len(ids) != 120 or set(ids) != wanted:
                raise ValueError(f'Incomplete or contaminated test set: {identity}/{variant}')
            for row in predictions:
                lab = lookup[row['stimulus_id']]
                if row['label'] != expected[row['stimulus_id']]:
                    raise ValueError('Saved prediction labels disagree with frozen task labels')
                for key in ('case_id', 'source_category', 'condition', 'original_stimulus_id'):
                    if row[key] != lab[key]:
                        raise ValueError(f'Prediction provenance mismatch: {key}')
            y = np.array([r['label'] for r in predictions])
            scores = np.array([r['probability'] for r in predictions])
            if not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all():
                raise ValueError('Invalid predicted probability')
            metrics, distributions[variant] = evaluate(y, scores, predictions, config)
            # Balanced labels make the two-class balanced accuracy equal ordinary accuracy.
            np.testing.assert_allclose(metrics['balanced_accuracy'], (y == (scores >= .5)).mean(), atol=1e-12)
            np.testing.assert_allclose(metrics['balanced_accuracy'], old['balanced_accuracy'], atol=1e-12)
            np.testing.assert_allclose(metrics['pointwise_95_ci']['balanced_accuracy'], old['pointwise_95_ci']['balanced_accuracy'], atol=1e-12)
            variant_values[variant] = metrics['balanced_accuracy']
            categories = {'pooled': metrics}
            for category in sorted({r['source_category'] for r in predictions}):
                mask = np.array([r['source_category'] == category for r in predictions])
                categories[category], _ = evaluate(y[mask], scores[mask], [r for r in predictions if r['source_category'] == category], config)
            for category, item in categories.items():
                table.append(dict(task=task, layer=layer, position=position, randomization_seed=seed,
                                  variant=variant, category=category, balanced_accuracy=item['balanced_accuracy'],
                                  ba_low=item['pointwise_95_ci']['balanced_accuracy'][0],
                                  ba_high=item['pointwise_95_ci']['balanced_accuracy'][1]))
        if position == 'text':
            baselines[task] = variant_values
        if layer == 33 and seed is None:
            diagnostics[task] = {}
            for variant in ('wording', 'membership'):
                difference = distributions[variant]['balanced_accuracy'] - distributions['original']['balanced_accuracy']
                interval = np.quantile(difference, [.025, .975]).tolist()
                np.testing.assert_allclose(interval, result['paired_diagnostic_differences'][variant]['balanced_accuracy']['pointwise_95_ci'], atol=1e-12)
                diagnostics[task][variant] = dict(difference=variant_values[variant]-variant_values['original'], pointwise_95_ci=interval)
    expected_identities = {(t, None, 'text', 'text') for t in TASKS}
    for task in TASKS:
        for seed in [None] + config['randomization_seeds']:
            for layer in range(34) if seed is None else config['randomization_layers']:
                expected_identities.add((task, seed, 'answer', layer))
    if identities != expected_identities:
        raise ValueError('Missing or unexpected layer/control fits')
    with (directory / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    write_json(directory / 'reported_checks.json', dict(prediction_records=len(results),
               predictions_verified=sum(len(v['predictions']) for r in results for v in r['evaluations'].values()),
               text_baselines=baselines, paired_final_layer_differences=diagnostics))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'runs/probes_v1')
    parser.add_argument('--export-fits', action='store_true', help='Build portable bundles from completed local fits first')
    args = parser.parse_args()
    for model in ('olmo7_base', 'qwen35_9b'):
        directory = args.run_dir.resolve() / model
        if args.export_fits:
            export_fits(directory)
        rows = recompute_metrics(directory)
        print(f'{model}: recomputed {len(rows)} accuracy/interval rows from saved predictions')


if __name__ == '__main__':
    main()
