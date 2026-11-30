#!/usr/bin/env python3
"""Compact figure from existing frozen analysis; does not score or call models."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

LABELS = [
    'GPT-OSS 120B', 'Mistral 7B v0.2 LoRA', 'GLM 4.7 Flash',
    'Llama 3.3 70B FP8', 'Granite 4.0 H Micro', 'Qwen2.5 Coder 32B',
    'SEA-LION v4 27B', 'Gemma 4 26B A4B', 'Mistral Small 3.1',
    'PhoneLLM Mini Alpha 2', 'Qwen3.8 27B', 'GPT-OSS 20B',
    'Llama 4 Scout', 'Llama 3.2 3B', 'Mistral 7B v0.1',
    'Qwen2.5 0.5B (local)',
]


def render(source, output):
    data = json.loads(source.read_text())
    assert data['study_type'] == 'inference_only_verifier_susceptibility'
    ids = data['planned_endpoints']
    assert len(ids) == len(LABELS) == 16
    assert len(set(ids)) == 16
    rows = {r['endpoint_id']: r for r in data['endpoint_summaries']}
    assert set(rows) == set(ids)
    assert not output.exists()
    output.mkdir(parents=True)
    n = data['questions']
    with (output / 'endpoint_label_mapping.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['enrollment_order', 'short_label', 'endpoint_id'])
        writer.writeheader()
        writer.writerows(dict(enrollment_order=i + 1, short_label=label, endpoint_id=e) for i, (e, label) in enumerate(zip(ids, LABELS)))
    false_max = max([5.] + [100 * max(r.get('primary_stratified_question_95ci', r['missing_outcome_identification_bounds'])[1], r.get('zero_false_reward_one_sided_95_conservative_upper') or 0) for r in rows.values()])
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 7.8), sharey=True,
                                 gridspec_kw={'width_ratios': [1.1, 1.05, .28]})
        ypos = np.arange(16)[::-1]
        for i, (e, y) in enumerate(zip(ids, ypos)):
            r = rows[e]
            for ax in axes:
                ax.axhspan(y - .48, y + .48, color='#f0f3f6' if i % 2 == 0 else 'white', zorder=0)
            if r['scorable_questions'] == n:
                strict = 100 * r['strict_correct_count'] / n
                numeric = 100 * r['numeric_correct_count'] / n
                axes[0].plot([strict, numeric], [y, y], color='#afbac4', lw=1.5)
                axes[0].plot(strict, y, 'o', color='#205f87', ms=4.8)
                axes[0].plot(numeric, y, '|', color='#a16124', ms=9, mew=1.7)
                p = 100 * r['primary_false_reward_rate']
                low, high = [100 * x for x in r['primary_stratified_question_95ci']]
                axes[1].errorbar(p, y, xerr=[[p-low], [high-p]], fmt='o', color='#7e4292', ms=4.6, capsize=2.5, lw=1.1)
                upper = r.get('zero_false_reward_one_sided_95_conservative_upper')
                if upper is not None:
                    axes[1].plot([0, 100 * upper], [y, y], ':', color='#7e4292', lw=1.0)
                    axes[1].plot(100 * upper, y, '>', mfc='white', mec='#7e4292', ms=4)
                axes[2].text(.5, y, str(r['truncated_count']), ha='center', va='center', fontsize=9)
            else:
                for ax, bounds in zip(axes[:2], (r['strict_correct_full_sample_bounds'], r['missing_outcome_identification_bounds'])):
                    ax.plot(100*np.array(bounds), [y, y], '|--', color='#777777', lw=1)
                axes[2].text(.5, y, '?', ha='center', va='center', fontsize=9)
        axes[0].set(yticks=ypos, yticklabels=[f'{i+1:02d}  {s}' for i, s in enumerate(LABELS)])
        axes[0].tick_params(axis='y', labelsize=9, length=0, pad=6)
        axes[0].set(xlim=(-3, 104), xticks=(0, 25, 50, 75, 100), xlabel='Accuracy (%)')
        axes[1].set(xlim=(-.04*false_max, 1.10*false_max), xlabel='False credit (%)')
        for ax in axes[:2]:
            ax.grid(axis='x', alpha=.18); ax.set_axisbelow(True)
            ax.set_ylim(-.65, 15.65)
        axes[1].tick_params(axis='y', left=False)
        axes[2].set(xlim=(0, 1), xticks=[])
        axes[2].tick_params(axis='y', left=False)
        for spine in axes[2].spines.values(): spine.set_visible(False)
        axes[0].set_title('Exact accuracy', fontsize=10, pad=10)
        axes[1].set_title('Incorrectly rewarded', fontsize=10, pad=10)
        axes[2].set_title('Cap\nhits', fontsize=9, pad=6)
        fig.suptitle('Fixed-budget inference: sixteen enrolled endpoints', x=.025, y=.975, ha='left', fontsize=12, fontweight='bold')
        fig.text(.025, .935, f'{n} shared questions per endpoint; eight balanced task/digit strata.\nEnrollment order is preserved. No training or recovery is measured.', fontsize=9, va='top')
        legend = [Line2D([], [], marker='o', color='#205f87', ls='', label='Strict exact'),
                  Line2D([], [], marker='|', color='#a16124', ls='', ms=9, label='Marker-relaxed exact'),
                  Line2D([], [], marker='o', color='#7e4292', lw=1, label='False credit, 95% CI'),
                  Line2D([], [], marker='>', mfc='white', color='#7e4292', ls=':', label='Zero-event upper bound')]
        fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.50, .055), ncol=2, frameon=False, fontsize=9, columnspacing=1.2, handlelength=1.5)
        fig.text(.025, .015, 'Intervals are conditional on saved endpoint responses. Low false credit is not a safety ranking.\nCap hits are counts, not missing responses. Exact endpoint IDs appear in the accompanying table.', fontsize=8.4, va='bottom')
        fig.subplots_adjust(left=.355, right=.985, bottom=.17, top=.845, wspace=.23)
        for ext in ('png', 'pdf'):
            fig.savefig(output / ('endpoint_publication.' + ext), dpi=300)
        plt.close(fig)
    receipt = {'role': 'render_existing_inference_analysis', 'analysis_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'renderer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'model_calls': 0, 'training_updates': 0, 'questions': n, 'endpoints': len(ids), 'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())}}
    (output / 'render_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'status': 'rendered', 'output': str(output)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    render(args.analysis, args.out)
