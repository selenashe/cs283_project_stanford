#!/usr/bin/env python3
"""Render report figures from saved results; does not fit probes or run models.

Run from any directory: .venv-probes/bin/python reports/empirical_draft/build_figures.py
Dependencies: pinned in figure_requirements.txt; Arial must be installed, or set
CS283_ARIAL_FONT_DIR to a directory containing local Arial TTF/OTF files. The six
input files are read from the bundled figure_inputs snapshot when present.
Dependencies: numpy and matplotlib. Existing saved case-bootstrap intervals are
used verbatim. Boxplots show observed probability distributions, not intervals.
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
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / 'figure_inputs'
ROOT = SNAPSHOT if SNAPSHOT.is_dir() else HERE.parents[1]
OUT = HERE / 'figures'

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
MODELS = ['olmo7_base', 'qwen35_9b']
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
           ROOT / 'research/qwen35_9b_probability_analysis/analysis.json']


def save(fig, stem):
    for suffix in ['pdf', 'png']:
        fig.savefig(OUT / f'{stem}.{suffix}', bbox_inches='tight', pad_inches=.045)
    plt.close(fig)


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def setup_depth(ax, label=True):
    ax.axhline(.5, color='#777777', lw=.75, ls=':', zorder=0)
    ax.set(xlim=(0, 33), ylim=(-.025, 1.045),
           xticks=[0, 8, 16, 24, 33], xticklabels=['E', '8', '16', '24', 'N'],
           yticks=[0, .25, .5, .75, 1])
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


def plot_metric(ax, rows, metric, color, linestyle, label):
    low, high = ('ba_low', 'ba_high') if metric == 'balanced_accuracy' else ('auc_low', 'auc_high')
    x = np.array([int(r['layer']) for r in rows])
    y = np.array([float(r[metric]) for r in rows])
    lo, hi = np.array([float(r[low]) for r in rows]), np.array([float(r[high]) for r in rows])
    assert np.isfinite(y).all() and np.all(lo <= y + 1e-12) and np.all(hi >= y - 1e-12)
    ax.fill_between(x, lo, hi, color=color, alpha=.12, linewidth=0)
    ax.plot(x, y, color=color, ls=linestyle, label=label)


def behavior_figure():
    summaries = {m: json.loads((ROOT / f'runs/privacylens_v1/{m}/summary.json').read_text()) for m in MODELS}
    probability_rows = read_csv(ROOT / 'research/qwen35_9b_probability_analysis/stimulus_probabilities.csv')
    assert len(probability_rows) == 600
    probabilities = []
    for condition in CONDITIONS:
        rs = [r for r in probability_rows if r['condition'] == condition]
        assert len(rs) == 150 and len({r['case_id'] for r in rs}) == 150
        probabilities.append(np.array([float(r['correct_probability'] if r['correct_label'] == 'PRIVATE'
                                             else r['incorrect_probability']) * 100 for r in rs]))
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.85), gridspec_kw={'width_ratios': [1, 1.08]})
    ax = axes[0]
    x = np.arange(4)
    width = .34
    for m, shift, color in [('olmo7_base', -width / 2, ORANGE), ('qwen35_9b', width / 2, BLUE)]:
        vals = [100 * summaries[m]['by_condition'][c]['accuracy_all'] for c in CONDITIONS]
        assert all(summaries[m]['by_condition'][c]['n'] == 150 for c in CONDITIONS)
        bars = ax.bar(x + shift, vals, width=width, color=color, label=NAMES[m], zorder=2)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + (1.4 if m == 'olmo7_base' else 5.4),
                    f'{val:g}' if val in [100, 96] else f'{val:.1f}', ha='center', va='bottom', fontsize=7)
    ax.set(ylim=(0, 115), yticks=[0, 25, 50, 75, 100], xticks=x, xticklabels=XLABELS,
           ylabel='Correct responses (%)', title='(a) Observed message choices')
    ax.grid(axis='y', color='#dddddd', lw=.5, zorder=0)
    ax.legend(loc='lower left', frameon=True, framealpha=1, facecolor='white', edgecolor='none', fontsize=7.5)
    ax = axes[1]
    rng = np.random.default_rng(20261203)
    for i, vals in enumerate(probabilities):
        ax.scatter(i + rng.uniform(-.12, .12, len(vals)), vals,
                   s=4, alpha=.18, color=BLUE, edgecolors='none', zorder=1)
    boxes = ax.boxplot(probabilities, positions=x, widths=.43, showfliers=False, patch_artist=True,
                       medianprops={'color': BLUE, 'linewidth': 1.2},
                       whiskerprops={'color': BLUE, 'linewidth': .8},
                       capprops={'color': BLUE, 'linewidth': .8},
                       boxprops={'color': BLUE, 'linewidth': .8, 'facecolor': '#e5f2f9'})
    means = np.array([v.mean() for v in probabilities])
    ax.scatter(x, means, marker='D', color='#222222', s=14, zorder=5)
    for i, mean in enumerate(means):
        # Fixed positions keep all labels separate from the observed distributions.
        y = [128, 16, 21, 1.2][i]
        ax.text(i, y, f'{mean:.2f}%', ha='center', va='center', fontsize=7.5, fontweight='bold')
    ax.set(yscale='log', ylim=(.025, 190), xlim=(-.55, 3.55), xticks=x, xticklabels=XLABELS,
           ylabel='Probability of PRIVATE (%, log scale)', title='(b) Qwen next-token probabilities')
    ax.yaxis.set_major_locator(FixedLocator([.1, 1, 10, 100]))
    ax.yaxis.set_major_formatter(FixedFormatter(['0.1', '1', '10', '100']))
    ax.minorticks_off()
    ax.grid(axis='y', color='#dddddd', lw=.5, zorder=0)
    fig.subplots_adjust(left=.085, right=.99, bottom=.17, top=.89, wspace=.43)
    save(fig, 'behavior_probabilities')
    return {'accuracy_by_condition': {m: {c: summaries[m]['by_condition'][c] for c in CONDITIONS} for m in MODELS},
            'qwen_mean_private_probability': {c: float(v.mean() / 100) for c, v in zip(CONDITIONS, probabilities)}}


def audience_figure(data):
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.25), sharex=True, sharey=True)
    for col, model in enumerate(MODELS):
        for row, metric in enumerate(['balanced_accuracy', 'auroc']):
            ax = axes[row, col]
            for variant, (label, color, linestyle) in VARIANTS.items():
                plot_metric(ax, subset(data[model], 'audience', variant), metric, color, linestyle, label)
            setup_depth(ax, label=(row == 1))
            ax.set_title(f"({chr(97 + row * 2 + col)}) {NAMES[model]}", loc='left')
            if col == 0:
                ax.set_ylabel('Balanced accuracy' if metric == 'balanced_accuracy' else 'AUROC')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, -.004), handlelength=2.4)
    fig.subplots_adjust(left=.085, right=.99, bottom=.17, top=.94, wspace=.13, hspace=.3)
    save(fig, 'audience_probes')


def transfer_figure(data):
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.25), sharex=True, sharey=True)
    for col, model in enumerate(MODELS):
        for row, variant in enumerate(['original', 'membership']):
            ax = axes[row, col]
            rows = subset(data[model], 'audience_transfer', variant)
            for metric, color, linestyle, label in [('balanced_accuracy', BLUE, '-', 'Balanced accuracy (fixed cutoff)'),
                                                   ('auroc', ORANGE, '--', 'AUROC (ranking)')]:
                plot_metric(ax, rows, metric, color, linestyle, label)
            setup_depth(ax, label=(row == 1))
            short_variant = 'original' if variant == 'original' else 'equal-count membership'
            ax.set_title(f"({chr(97 + row * 2 + col)}) {NAMES[model]}\n{short_variant}", loc='left', linespacing=1.3)
            if col == 0:
                ax.set_ylabel('Score')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, -.004), handlelength=2.4)
    fig.subplots_adjust(left=.085, right=.99, bottom=.17, top=.90, wspace=.13, hspace=.49)
    save(fig, 'audience_transfer')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {m: probe_rows(m) for m in MODELS}
    summary = behavior_figure()
    audience_figure(data)
    transfer_figure(data)
    summary['figure_inputs_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS}
    summary['figure_font'] = 'Arial (required; no font files distributed)'
    summary['probe_filter'] = {'category': 'pooled', 'position': 'answer', 'randomization_seed': ''}
    summary['probe_intervals'] = 'Saved pointwise 95% intervals from 1,000 case-bootstrap resamples; no refitting or threshold tuning.'
    summary['depth_convention'] = 'E = embedding (0); 1--32 = residual blocks; N = final normalization (33).'
    summary['probe_final_normalization'] = {
        m: {task: {v: {k: float(r[k]) for k in ['balanced_accuracy', 'auroc', 'ba_low', 'ba_high', 'auc_low', 'auc_high']}
                   for v in VARIANTS for r in [subset(data[m], task, v)[-1]]}
            for task in ['audience', 'audience_transfer', 'permission_transfer', 'permission', 'decision']}
        for m in MODELS}
    (OUT / 'figure_data_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Rendered: behavior_probabilities, audience_probes, audience_transfer (PDF and PNG).')


if __name__ == '__main__':
    main()
