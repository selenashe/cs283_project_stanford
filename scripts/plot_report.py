#!/usr/bin/env python3
"""Render report figures from saved results; does not fit probes or run models.

Run from any directory: python scripts/plot_report.py
Dependencies: pinned in requirements.txt; Arial must be installed, or set
CS283_ARIAL_FONT_DIR to a directory containing local Arial TTF/OTF files. Inputs are read directly from canonical repository results.
Case-bootstrap intervals recomputed by probe_results.py are used verbatim. Boxplots show observed probability distributions, not intervals.
"""
import csv
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/paper/figures'

# Arial is mandatory: fail with setup instructions rather than substitute a font.
font_dir = os.environ.get('CS283_ARIAL_FONT_DIR')
if font_dir:
    font_path = Path(font_dir)
    if not font_path.is_dir():
        raise RuntimeError('CS283_ARIAL_FONT_DIR must point to an existing Arial font directory.')
    for font in font_path.iterdir():
        if font.suffix.lower() in {'.ttf', '.otf'}:
            font_manager.fontManager.addfont(str(font))
try:
    font_manager.findfont(font_manager.FontProperties(family='Arial'), fallback_to_default=False)
except ValueError as error:
    raise RuntimeError('Arial is required. Install Arial or set CS283_ARIAL_FONT_DIR to a local directory containing Arial fonts; font files are not bundled.') from error
MODELS = ['qwen35_9b', 'olmo7_base']
NAMES = {'olmo7_base': 'OLMo 7B base', 'qwen35_9b': 'Qwen3.5-9B'}
CONDITIONS = ['P1_S1', 'P0_S1', 'P1_S0', 'P0_S0']
XLABELS = ['$P{=}1$\n$S{=}1$', '$P{=}0$\n$S{=}1$',
           '$P{=}1$\n$S{=}0$', '$P{=}0$\n$S{=}0$']
BLUE, ORANGE, GREEN = '#0072B2', '#D55E00', '#009E73'
VARIANTS = {'original': ('Original', BLUE, '-'),
            'wording': ('Alternative wording', ORANGE, '--'),
            'membership': ('Equal-count membership', GREEN, '-.')}
plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8.5,
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
    'mathtext.sf': 'Arial', 'mathtext.tt': 'Arial', 'mathtext.cal': 'Arial',
    'mathtext.fallback': None,
    'axes.titlesize': 9, 'axes.labelsize': 9,
    'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .65, 'lines.linewidth': 1.55,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.dpi': 220, 'figure.facecolor': 'white',
})

INPUTS = [ROOT / f'runs/privacylens_v1/{m}/summary.json' for m in MODELS]
INPUTS += [ROOT / f'runs/probes_v1/{m}/metrics.csv' for m in MODELS]
INPUTS += [ROOT / 'research/qwen35_9b_probability_analysis/stimulus_probabilities.csv',
           ROOT / 'research/qwen35_9b_probability_analysis/orange_condition_comparisons.json']


def save(fig, stem):
    for suffix in ['pdf', 'png']:
        fig.savefig(OUT / f'{stem}.{suffix}', bbox_inches='tight', pad_inches=.045)
    plt.close(fig)


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def setup_depth(ax, label=True):
    ax.axhline(50, color='#777777', lw=.75, ls=':', zorder=0)
    ax.set(xlim=(0, 33), ylim=(-2.5, 104.5),
           xticks=[0, 8, 16, 24, 33], xticklabels=['E', '8', '16', '24', 'N'],
           yticks=[0, 25, 50, 75, 100])
    if label:
        ax.set_xlabel('Representation depth')
    ax.grid(axis='y', color='#dedede', lw=.5, zorder=-1)


def probe_rows(model):
    rows = read_csv(ROOT / f'runs/probes_v1/{model}/metrics.csv')
    return [r for r in rows if r['category'] == 'pooled'
            and r['randomization_seed'] == '' and r['position'] == 'answer']


def subset(rows, task, variant):
    selected = sorted([r for r in rows if r['task'] == task and r['variant'] == variant],
                      key=lambda r: int(r['layer']))
    assert [int(r['layer']) for r in selected] == list(range(34))
    return selected


def plot_accuracy(ax, rows, color, linestyle, label):
    x = np.array([int(r['layer']) for r in rows])
    y = np.array([float(r['balanced_accuracy']) for r in rows]) * 100
    lo = np.array([float(r['ba_low']) for r in rows]) * 100
    hi = np.array([float(r['ba_high']) for r in rows]) * 100
    assert np.isfinite(y).all() and np.all(lo <= y + 1e-10) and np.all(hi >= y - 1e-10)
    ax.fill_between(x, lo, hi, color=color, alpha=.12, linewidth=0)
    ax.plot(x, y, color=color, ls=linestyle, label=label)


def behavior_figures():
    """Render one condition-accuracy bar chart for each evaluated model."""
    summaries = {m: json.loads((ROOT / f'runs/privacylens_v1/{m}/summary.json').read_text()) for m in MODELS}
    x = np.arange(4)
    for model, color, stem in [('qwen35_9b', BLUE, 'behavior_qwen'), ('olmo7_base', ORANGE, 'behavior_olmo')]:
        fig, ax = plt.subplots(figsize=(3.2, 3.05), layout='constrained')
        vals = [100 * summaries[model]['by_condition'][c]['accuracy_all'] for c in CONDITIONS]
        assert all(summaries[model]['by_condition'][c]['n'] == 150 for c in CONDITIONS)
        bars = ax.bar(x, vals, width=.60, color=color, zorder=2)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 2,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=8)
        ax.set(ylim=(0, 112), yticks=[0, 25, 50, 75, 100], xticks=x, xticklabels=XLABELS,
               ylabel='Correct responses (%)', title=NAMES[model])
        ax.grid(axis='y', color='#dddddd', lw=.5, zorder=0)
        save(fig, stem)
    return {'accuracy_by_condition': {m: {c: summaries[m]['by_condition'][c] for c in CONDITIONS} for m in MODELS}}


def probability_figure():
    """Plot incorrect-answer probabilities with paired-test significance brackets."""
    source = ROOT / 'research/qwen35_9b_probability_analysis/stimulus_probabilities.csv'
    rows = read_csv(source)
    comparisons = json.loads((source.parent / 'orange_condition_comparisons.json').read_text())
    assert comparisons['input_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert len(rows) == 600
    probabilities = []
    for condition in CONDITIONS:
        rs = [r for r in rows if r['condition'] == condition]
        assert len(rs) == 150 and len({r['case_id'] for r in rs}) == 150
        wrong_label = 'PUBLIC' if condition == 'P1_S1' else 'PRIVATE'
        assert all(r['incorrect_label'] == wrong_label for r in rs)
        probabilities.append(np.array([float(r['incorrect_probability']) * 100 for r in rs]))
    fig, ax = plt.subplots(figsize=(6.5, 4.0), layout='constrained')
    x = np.arange(4)
    rng = np.random.default_rng(20261203)
    colors = [BLUE, BLUE, ORANGE, BLUE]
    for i, vals in enumerate(probabilities):
        ax.scatter(i + rng.uniform(-.12, .12, len(vals)), vals,
                   s=9, alpha=.25, color=colors[i], edgecolors='none', zorder=1)
    boxes = ax.boxplot(probabilities, positions=x, widths=.43, showfliers=False, patch_artist=True,
                       medianprops={'color': '#222222', 'linewidth': 1.2},
                       whiskerprops={'color': '#555555', 'linewidth': .8},
                       capprops={'color': '#555555', 'linewidth': .8})
    for box, color in zip(boxes['boxes'], colors):
        box.set(facecolor=color, edgecolor=color, alpha=.25)
    means = np.array([v.mean() for v in probabilities])
    ax.scatter(x, means, marker='D', color='#222222', s=22, zorder=5, label='Mean')
    for i, mean in enumerate(means):
        ax.annotate(f'{mean:.2f}%', (i, mean), xytext=(23, 0), textcoords='offset points',
                    ha='left', va='center', fontsize=8, fontweight='bold')
    labels = [label + '\nWrong: ' + ('PUBLIC' if c == 'P1_S1' else 'PRIVATE') for label, c in zip(XLABELS, CONDITIONS)]
    # Nested brackets compare the orange condition with each blue condition.
    # Stars use saved multiplicity-adjusted p-values, not visual separation.
    bracket_heights = {'P0_S0': 17.6, 'P0_S1': 19.3, 'P1_S1': 21.0}
    annotations = {}
    for comparison in comparisons['comparisons']:
        other = comparison['comparison_condition']
        assert comparison['orange_condition'] == 'P1_S0'
        other_x = CONDITIONS.index(other)
        p_value = comparison['bonferroni_adjusted_p_value']
        assert 0 <= p_value <= 1
        np.testing.assert_allclose(means[2] - means[other_x], comparison['mean_difference_percentage_points'], atol=1e-12)
        stars = '***' if p_value < .001 else '**' if p_value < .01 else '*' if p_value < .05 else 'ns'
        left, right = sorted([2, other_x])
        height = bracket_heights[other]
        ax.plot([left, left, right, right], [height - .4, height, height, height - .4],
                color='#444444', lw=.8, zorder=6)
        ax.text((left + right) / 2, height + .08, stars, ha='center', va='bottom',
                fontsize=10, color='#222222')
        annotations[other] = {'adjusted_p_value': p_value, 'stars': stars}
    ax.set(ylim=(-.35, 23.2), xlim=(-.55, 3.75), xticks=x, xticklabels=labels,
           yticks=[0, 5, 10, 15], ylabel='Probability of the incorrect answer (%)',
           title='Qwen3.5-9B: perfect accuracy, uneven answer probabilities')
    ax.grid(axis='y', color='#dddddd', lw=.5, zorder=0)
    ax.legend(frameon=False, loc='upper right')
    save(fig, 'qwen_incorrect_probabilities')
    return {'qwen_mean_incorrect_probability': {c: float(v.mean() / 100) for c, v in zip(CONDITIONS, probabilities)},
            'qwen_plotted_token': {c: 'PUBLIC' if c == 'P1_S1' else 'PRIVATE' for c in CONDITIONS},
            'qwen_significance_brackets': annotations,
            'qwen_significance_test': comparisons['permutation_test']}


def audience_figure(data):
    """Plot audience-decoding accuracy by depth across the three prompt formats."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.6), sharex=True, sharey=True)
    for ax, model in zip(axes, MODELS):
        for variant, (label, color, linestyle) in VARIANTS.items():
            plot_accuracy(ax, subset(data[model], 'audience', variant), color, linestyle, label)
        setup_depth(ax)
        ax.set_title(NAMES[model], loc='left')
    axes[0].set_ylabel('Audience-decoding accuracy (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(.5, -.004), handlelength=2.4)
    fig.subplots_adjust(left=.085, right=.99, bottom=.24, top=.90, wspace=.13)
    save(fig, 'audience_probes')


def main():
    """Regenerate only the four figure panels included in the current manuscript."""
    OUT.mkdir(parents=True, exist_ok=True)
    data = {m: probe_rows(m) for m in MODELS}
    summary = behavior_figures()
    summary.update(probability_figure())
    audience_figure(data)
    summary['figure_inputs_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS}
    summary['figure_font'] = 'Arial (required; no font files distributed)'
    summary['probe_filter'] = {'category': 'pooled', 'position': 'answer', 'randomization_seed': ''}
    summary['probe_intervals'] = 'Saved pointwise 95% intervals from 1,000 case-bootstrap resamples; no refitting or threshold tuning.'
    summary['depth_convention'] = 'E = embedding (0); 1--32 = residual blocks; N = final normalization (33).'
    summary['probe_final_normalization'] = {
        m: {task: {v: {k: float(r[k]) for k in ['balanced_accuracy', 'ba_low', 'ba_high']}
                   for v in VARIANTS for r in [subset(data[m], task, v)[-1]]}
            for task in ['audience', 'permission']}
        for m in MODELS}
    (OUT / 'figure_data_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Rendered: behavior_qwen, behavior_olmo, qwen_incorrect_probabilities, audience_probes (PDF and PNG).')


if __name__ == '__main__':
    main()
