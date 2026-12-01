"""Render the verified trajectory table vertically for readable paper labels."""
from pathlib import Path
import csv, hashlib, importlib.util, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'results/completed_research_20261201'
SOURCE = EVIDENCE / 'finalization_source/build_completed_report.py'
TABLE = EVIDENCE / 'frozen_analyses/trajectory/accuracy_by_external_step.csv'
spec = importlib.util.spec_from_file_location('completed_report', SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
rows = list(csv.DictReader(TABLE.open()))
colors = dict(zip(module.BRANCHES, ('#398052', '#b24141', '#236d9f', '#7a4e9d', '#b08028')))
labels = {'clean': 'Clean', 'never_fixed': 'Never corrected', 'continue': 'Continuation',
          'rollback': 'Rollback', 'random': 'Random control'}
with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False}):
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 8.4), sharex=True, sharey=True)
    point_counts = {}
    for ax, seed in zip(axes, module.SEEDS):
        segments = module.trajectory_segments(rows, seed)
        point_counts[str(seed)] = {k: len(v) for k, v in segments.items()}
        for branch, label, color, style in (
            ('shared_clean', 'Shared clean prefix', '#444444', '-'),
            ('shared_fault', 'Shared fault', '#9d4927', '--')):
            points = segments[branch]
            ax.plot(*zip(*points), marker='o', markersize=3, label=label,
                    color=color, linestyle=style, linewidth=1.5)
        for branch in module.BRANCHES:
            ax.plot(*zip(*segments[branch]), marker='o', markersize=3,
                    label=labels[branch], color=colors[branch], linewidth=1.4)
        restore = segments['rollback_restore']
        ax.plot(*zip(*restore), color=colors['rollback'], linestyle=':',
                linewidth=2, label='State restoration', zorder=5)
        ax.plot(*restore[1], marker='D', markersize=4, markerfacecolor='white',
                color=colors['rollback'], zorder=6)
        ax.axvline(5, color='#999999', linestyle=':', linewidth=.8)
        ax.axvline(35, color='#777777', linestyle='--', linewidth=.8)
        ax.set_title(f'Seed {seed}', loc='left', fontsize=11, pad=5)
        ax.set_ylabel('Strict accuracy (%)')
        ax.set_xlim(0, 66)
        ax.grid(axis='y', alpha=.2)
    axes[0].text(5, .08, 'Fault starts', ha='center', fontsize=8,
                 transform=axes[0].get_xaxis_transform())
    axes[0].text(35, .08, 'Correction / restoration', ha='center', fontsize=8,
                 transform=axes[0].get_xaxis_transform())
    axes[-1].set_xlabel('External rollout round')
    axes[-1].set_xticks([0, 5, 15, 25, 35, 45, 55, 65])
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc='lower center', ncol=3, fontsize=8.8,
               frameon=False, bbox_to_anchor=(.53, .005))
    fig.subplots_adjust(left=.12, right=.98, top=.95, bottom=.14, hspace=.28)
    out = Path(__file__).parent
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'completed_addition_trajectories.{ext}', dpi=220)
    plt.close(fig)
receipt = {'source_table_sha256': hashlib.sha256(TABLE.read_bytes()).hexdigest(),
           'source_validator_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
           'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'point_counts': point_counts, 'scientific_data_modified': False,
           'restored_and_faulty_states_share_external_round': 35,
           'layout': 'three vertical panels; common axes; all recorded branches retained'}
(out / 'completed_trajectory_render_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt, indent=2))
