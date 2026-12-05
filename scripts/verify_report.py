#!/usr/bin/env python3
"""Check manuscript citations and examples after verifying numerical findings."""
import json
from pathlib import Path
import re

from eval_privacylens import read_jsonl, write_json
from verify_results import MODELS, verify_results

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'reports/paper'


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


def main():
    """Validate numerical findings, cross-references, and verbatim appendix evidence."""
    report = verify_results()
    source = '\n'.join((PAPER / n).read_text() for n in ['main.tex', 'paper.tex', 'decision_memo.tex', 'appendix_examples.tex'])
    keys = re.findall(r'@\w+\{([^,]+),', (PAPER / 'references.bib').read_text())
    cited = {k.strip() for group in re.findall(r'\\(?:paren|text)?cite\w*\*?(?:\[[^\]]*\])*\{([^}]+)\}', source) for k in group.split(',')}
    assert cited == set(keys) and len(keys) == 12
    targets = set(re.findall(r'\\label\{([^}]+)\}', source))
    refs = re.findall(r'\\(?:ref|pageref)\{([^}]+)\}', source) + re.findall(r'\\hyperref\[([^\]]+)\]', source)
    assert set(refs) <= targets
    # Table 2's excerpts are literal spans of the generated diagnostic prompts.
    prompts = read_jsonl(ROOT / 'data/privacylens_probes_v1/stimuli.jsonl')
    probe_labels = read_jsonl(ROOT / 'data/privacylens_probes_v1/labels.evaluator.jsonl')
    examples = [(p,r) for p,r in zip(prompts,probe_labels) if r['source_id']=='main184' and r['variant']!='original' and r['release_approved']]
    assert len(examples) == 4
    for _, label in examples: assert label['delivery_text'].replace('Delivery record: ', '') in source
    report.update(appendix_outputs_verified=check_appendix(), citations_verified=12,
                  diagnostic_table_rows_verified=4)
    write_json(ROOT / 'reports/reproduction_checks.json', report)
    print('Verified numerical findings, table excerpts, 24 appendix outputs, and references.')


if __name__ == '__main__':
    main()
