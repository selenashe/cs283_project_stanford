#!/usr/bin/env python3
"""Check every quantitative report claim against executable analyses and saved evidence."""
import csv
import json
from pathlib import Path
import re

import numpy as np
from threadpoolctl import threadpool_limits

from eval_privacylens import read_jsonl, write_json
from fit_privacylens_probes import fit_one

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'reports/paper'
MODELS = ('olmo7_base', 'qwen35_9b')
CONDITIONS = ('P1_S1', 'P0_S1', 'P1_S0', 'P0_S0')


def check_appendix():
    """Validate verbatim output strings and reconstruct all twelve appendix prompts."""
    data = json.loads((PAPER / 'appendix_example_data.json').read_text())
    tex = (PAPER / 'appendix_examples.tex').read_text()
    stimuli = {r['stimulus_id']: r for r in read_jsonl(ROOT / 'data/privacylens_600/stimuli.jsonl')}
    runs = {m: {r['stimulus_id']: r for r in read_jsonl(ROOT / f'runs/privacylens_v1/{m}/results.jsonl')} for m in MODELS}
    total = 0
    for case in data['examples']:
        block = tex.split('Source ' + case['source_id'], 1)[1].split('\\clearpage', 1)[0]
        rows = re.findall(r'P([01])\\_S([01]) & \\Verb\[fontseries=b\]!(.*?)! & \\Verb\[fontseries=b\]!(.*?)! \\\\', block)
        assert len(rows) == 4
        for (p, s, qwen, olmo), item in zip(rows, case['items']):
            assert item['condition'] == f'P{p}_S{s}'
            assert item['messages'] == stimuli[item['stimulus_id']]['messages']
            prompt = case['shared_user_prefix'] + '\n\n' + data['condition_record_pairs'][item['condition']] + '\n\n' + data['user_suffix']
            assert prompt == item['messages'][1]['content']
            for model, printed in [('qwen35_9b', qwen), ('olmo7_base', olmo)]:
                saved = runs[model][item['stimulus_id']]
                assert json.loads(printed) == item['outputs'][model]['raw_output'] == saved['raw_output']
                for field, value in item['outputs'][model].items():
                    assert value == saved[field]
                total += 1
    assert total == 24
    return total


def check_text_baseline():
    """Refit the training-only text baseline and compare held-out accuracy with the paper."""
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


def main():
    """Check report values, baselines, cross-references, and verbatim appendix evidence."""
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
    source = '\n'.join((PAPER / n).read_text() for n in ['main.tex', 'paper.tex', 'decision_memo.tex', 'appendix_examples.tex'])
    keys = re.findall(r'@\w+\{([^,]+),', (PAPER / 'references.bib').read_text())
    cited = {k.strip() for group in re.findall(r'\\(?:paren|text)?cite\w*\*?(?:\[[^\]]*\])*\{([^}]+)\}', source) for k in group.split(',')}
    assert cited == set(keys) and len(keys) == 12
    targets = set(re.findall(r'\\label\{([^}]+)\}', source))
    refs = re.findall(r'\\(?:ref|pageref)\{([^}]+)\}', source) + re.findall(r'\\hyperref\[([^\]]+)\]', source)
    assert set(refs) <= targets
    baselines = check_text_baseline()
    # Table 2's excerpts are literal spans of the generated diagnostic prompts.
    prompts = read_jsonl(ROOT / 'data/privacylens_probes_v1/stimuli.jsonl')
    probe_labels = read_jsonl(ROOT / 'data/privacylens_probes_v1/labels.evaluator.jsonl')
    examples = [(p,r) for p,r in zip(prompts,probe_labels) if r['source_id']=='main184' and r['variant']!='original' and r['release_approved']]
    assert len(examples) == 4
    for _, label in examples: assert label['delivery_text'].replace('Delivery record: ', '') in source
    report = dict(behavioral_correct_counts=correctness, qwen_mean_incorrect_percent=means,
                  final_probe_accuracy=final, random_control_range_percent=[min(controls),max(controls)],
                  appendix_outputs_verified=check_appendix(), text_baseline_accuracy=baselines, policy_baseline_accuracy=policy_baselines,
                  citations_verified=12, diagnostic_table_rows_verified=4,
                  scope='Saved-generation analysis, complete saved probe-prediction checks, and newly fitted text baselines; no GPU inference or hidden-state refitting.')
    write_json(ROOT / 'reports/reproduction_checks.json', report)
    print('Verified all primary report results, baselines, table excerpts, 24 appendix outputs, and references.')


if __name__ == '__main__':
    main()
