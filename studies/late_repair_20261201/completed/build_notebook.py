"""Build and execute a portable notebook from the exact completed study assets."""
from __future__ import annotations
import base64
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

ROOT = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip() + '\n'}


def code(text, hidden=False):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {'cellView': 'form'} if hidden else {}, 'outputs': [], 'source': text.strip() + '\n'}


def build():
    names = ['render_followup.py', 'portable_replay.py', 'original_study/primary_endpoint.csv']
    names += [str(p.relative_to(ROOT)) for p in sorted((ROOT / 'analysis').iterdir()) if p.is_file()]
    names += ['frozen_analysis/' + n for n in ['analyze_late_repair.py', 'audit_late_repair.py', 'independent_scoring.py', 'protocol.md']]
    names += ['reproduction/run_proof/' + n for n in ['REANALYSIS_VERIFIED.json', 'FREEZE.json', 'manifest.json', 'study_config.json', 'COLAB_FIGURE_RECEIPT.json', 'preflight_summary.json']]
    names += [str(p.relative_to(ROOT)) for p in sorted((ROOT / 'diagnostics').iterdir()) if p.is_file()]
    names += ['reproduction/export_run_diagnostics.py', 'reproduction/render_run_diagnostics.py']
    files = {n: (ROOT / n).read_bytes() for n in names}
    manifest = {
        'description': 'Exact completed tables and receipts, immutable analysis source, and post-run display utilities.',
        'files': {n: {'bytes': len(b), 'sha256': digest(b)} for n, b in sorted(files.items())},
        'default_execution': 'Replay completed tables on CPU; no network, model calls, training, or new statistical resampling.',
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    (ROOT / 'payload_manifest.json').write_bytes(manifest_bytes)
    files['payload_manifest.json'] = manifest_bytes
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for n, data in sorted(files.items()):
            info = zipfile.ZipInfo(n, date_time=(2026, 12, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    payload = memory.getvalue()
    (ROOT / 'embedded_analysis_payload.zip').write_bytes(payload)
    setup = '''# @title Load exact completed evidence and verify its bytes
import base64, hashlib, importlib.util, io, json, stat, tempfile, zipfile
from pathlib import Path
from IPython.display import display, Image, Markdown
from PIL import Image as PILImage
def display_figure(path):
    # Keep the entire figure; only reduce the embedded display resolution.
    # Full-resolution PNG and vector PDF exports remain in the figure directory.
    with PILImage.open(path) as picture:
        picture.thumbnail((2200, 2200), PILImage.Resampling.LANCZOS)
        memory = io.BytesIO()
        picture.save(memory, format='PNG')
    display(Image(data=memory.getvalue(), width=1100))
# This compressed payload contains the seven CSVs, passed receipts and source.
# It contains no model weights, training invocation, credentials or network request.
PAYLOAD_SHA256 = __PAYLOAD_HASH__
PAYLOAD_BASE64 = __PAYLOAD_BASE64__
payload = base64.b64decode(PAYLOAD_BASE64)
assert hashlib.sha256(payload).hexdigest() == PAYLOAD_SHA256, 'Payload hash mismatch'
RELEASE = Path(tempfile.mkdtemp(prefix='rlvr_completed_release_'))
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    assert archive.testzip() is None, 'Payload CRC mismatch'
    for member in archive.infolist():
        assert (RELEASE / member.filename).resolve().is_relative_to(RELEASE.resolve())
        assert not stat.S_ISLNK(member.external_attr >> 16)
    archive.extractall(RELEASE)
spec = importlib.util.spec_from_file_location('portable_replay', RELEASE / 'portable_replay.py')
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
manifest, prior_reanalysis = replay.verify_payload(RELEASE)
print('Verified: seven exact CSV tables, completed audit, frozen CPU source and live reanalysis proof.')
print('Prior raw replay:', prior_reanalysis['status'], 'at', prior_reanalysis['completed_utc'])
print('Default mode: saved-table replay on CPU. No model calls, training or new resampling.')
'''.replace('__PAYLOAD_HASH__', repr(digest(payload))).replace('__PAYLOAD_BASE64__', repr(base64.b64encode(payload).decode()))
    render = '''# @title Render the six research figures from the verified tables
state, FIGURES, replay_receipt = replay.replay(RELEASE)
print('Rendered six complete figures in PNG and PDF, plus the detailed results report.')
print('Independent scoring audit:', state['audit']['counts'], '; disagreements =', state['audit']['scoring_disagreements'])
print('This invocation reloaded large raw responses:', replay_receipt['raw_files_reverified_this_invocation'])
'''
    cells = [
        md('''# Completed RLVR results: late verifier correction

**Corrected continuation finished 1.63 percentage points above full-state rollback; rollback had the smaller time-averaged deficit and met the operational recovery criterion earlier.**

This notebook presents the completed December 1 follow-up and keeps the original primary result visible. It runs on a standard CPU with Python, NumPy, Matplotlib and IPython. All seven exact CSV tables and the passed analysis, scoring audit and live raw-reanalysis receipts are embedded. **Run all** verifies those bytes and recreates six core figures and two separately labeled exploratory figures. The optional final section can verify and reanalyze a separately supplied completed evidence archive. No cell trains a model.

The follow-up completed all 12 branches and was audited at **2026-12-01 18:04:59 UTC**. A subsequent CPU replay of the raw evidence reproduced all seven CSVs and both analysis/audit receipts byte for byte at **18:34:45 UTC**. The default notebook does not repeat that raw replay; it validates the saved receipt and renders its exact tables.'''),
        md('''## Fixed design and scope

Three existing source histories, 1173, 1271 and 1379, each produced four branches: clean, never corrected, corrected continuation and full-state rollback. The late intervention followed faulty exposure through original round 65. Each branch then received 30 rollout rounds. Rollback restored the complete round-5 state, including optimizer, scheduler, random state and data position; its round-zero measurement is immediately after restoration.

The fresh holdout contains 2,048 addition and 2,048 subtraction question identities. Addition was evaluated at follow-up rounds 0, 10, 20 and 30; subtraction at 0 and 30. The protocol and analysis were frozen before new held-out responses, after choosing the late intervention from earlier evidence. These are three selected histories, not new independent seed replications.

The primary difference is **rollback minus corrected continuation in strict addition accuracy at round 30**, averaged across the three fixed histories. The 19,999-draw question bootstrap preserves each question's full three-history vector. It measures question-sampling uncertainty conditional on these histories, not a population effect across new training seeds.'''),
        code(setup, True), code(render),
        md('''## Continued faulty rewards produced further loss

Mean addition accuracy at round 30 was 92.50% for clean, 92.53% for corrected continuation, 90.90% for rollback and 73.78% for never corrected. Thick lines average the three fixed histories; faint lines retain their individual trajectories. The final near-match between clean and continuation does not establish equivalence.'''),
        code("display_figure(FIGURES / 'aggregate_addition_trajectory.png')"),
        md('''## The primary endpoint favored corrected continuation in these histories

Rollback minus continuation was **−1.628 percentage points**, with a 95% conditional question-bootstrap interval **[−2.246, −1.025]**. Equivalently, continuation was 1.628 points higher, interval [1.025, 2.246]. The conservative Hoeffding sensitivity interval for the original contrast was **[−7.630, 4.374]**, crossing zero. The result is not a general superiority or equivalence claim. Individual histories are descriptive points; their paired tests form the prespecified secondary Holm family.'''),
        code("display_figure(FIGURES / 'primary_endpoint.png')"),
        md('''## Individual histories support the same endpoint direction

Continuation ended above rollback in each of the three selected histories. Connecting scheduled observations does not recover the unobserved path between checks.'''),
        code("display_figure(FIGURES / 'addition_trajectories.png')"),
        md('''## Rollback reduced the average deficit during repair

The normalized trapezoid over rounds 0, 10, 20 and 30 gave a mean deficit below clean of 1.137 points for rollback and 3.887 for continuation. Their paired deficit difference was −2.751 points, interval [−3.809, −1.714]. This secondary measure includes the immediate restoration effect. These pointwise intervals do not replace the primary endpoint or imply a familywise significance claim.'''),
        code("display_figure(FIGURES / 'time_averaged_deficits.png')"),
        md('''## Operational recovery separates onset, confirmation and censoring

All three fresh clean-minus-faulty gaps exceeded five points, enabling the frozen recovery analysis. Recovery requires a deficit no greater than five points from simultaneous clean accuracy at **three consecutive scheduled checks**. Rollback qualified starting at round 0 and was confirmed at round 20 in every history. Continuation qualified starting at round 10 and was confirmed at round 30 for history 1379; the other two histories were right-censored at round 30. A censored result means the required sequence was not observed within this budget. The criterion does not establish equivalence or permanent recovery.'''),
        code("display_figure(FIGURES / 'operational_recovery_timeline.png')"),
        md('''## Equal round budgets did not equalize measured work

Each condition received 90 new rollout rounds across the three histories, with 30 rounds per history-condition pair. Actual updates, generated tokens and measured durations differed. Recorded training-round time and its generation/update components are alternative summaries; do not add them. The figure excludes original training, setup, restoration and export. Evaluation is counted once per call.'''),
        code("display_figure(FIGURES / 'measured_costs.png')"),
        md('''## Post-run exploratory diagnostics

The next two figures were derived after the run from the same completed, audited raw evidence. They are descriptive additions, with no new inferential intervals, smoothing or endpoint selection. The verified exporter retains all 48 scheduled work checkpoints and all 360 training rounds.

The first plots held-out addition accuracy against each history's own cumulative new training tokens. Its x-axis is measured work, so histories are shown separately. At round zero, rollback already includes restoration. This display does not isolate token use as a causal explanation.'''),
        code('''DIAGNOSTIC_FIGURES, diagnostic_receipt = replay.replay_diagnostics(RELEASE)
print('Diagnostic role:', diagnostic_receipt['analysis_role'])
display_figure(DIAGNOSTIC_FIGURES / 'accuracy_by_training_tokens.png')'''),
        md('''The second compares reward acceptance with strict correctness on exactly the same 64 training responses per round, for the never-corrected branch. Its shaded gap is the false-award percentage. This is sampled training correctness, not held-out accuracy; the two measurements should not be mixed. Every one of the 30 additional rounds is shown. The other three branches recorded zero false awards during these rounds.'''),
        code("display_figure(DIAGNOSTIC_FIGURES / 'reward_vs_training_correctness.png')"),
        md('''## Keep the original result separate

The original study's primary rollback-minus-continuation estimate was **+0.146 percentage points**, with 95% conditional question interval **[−0.456, +0.749]**. That original interval crossed zero. The late-repair follow-up used a later intervention and fresh question identities, so these estimates should not be pooled or treated as two independent replications. The original exact primary table remains included for inspection.'''),
        code('''import csv
original = list(csv.DictReader((RELEASE / 'original_study/primary_endpoint.csv').open()))[0]
print('Original primary estimate (pp):', original['mean_difference_pp'])
print('Original conditional 95% interval (pp):', original['percentile_95ci_pp'])
print('Original uncertainty scope:', original['uncertainty_scope'])
print('\\nExact follow-up tables:')
for name in replay.CSV_NAMES:
    print(f"  {name}.csv: {len(state['tables'][name])} rows; SHA-256 {replay.sha256(RELEASE / 'analysis' / (name + '.csv'))}")
# Change this display-only option to inspect every row in all seven exact tables.
DISPLAY_ALL_TABLES = False
if DISPLAY_ALL_TABLES:
    renderer = replay.load_renderer(RELEASE)
    for name in replay.CSV_NAMES:
        rows = state['tables'][name]
        display(Markdown('### ' + name + '\\n\\n' + renderer.markdown_table(list(rows[0]), [list(r.values()) for r in rows])))
'''),
        md('''## Provenance and completed raw replay

The frozen protocol commit is [`140fe209a2fe4c01e720cf929d9f1719bc8dbd39`](https://github.com/IshanShivanshBangroo/rlvr-verifier-recovery/commit/140fe209a2fe4c01e720cf929d9f1719bc8dbd39). The reporting utility was added after the run and changes no frozen analysis. Its SHA-256, all embedded file hashes and each rendered figure hash are recorded in the generated manifests and replay receipt. The embedded frozen CPU analyzer, audit and independent scorer are checked against the original freeze.

The independent audit checked **147,456 scheduled evaluation responses and 23,040 training responses**, with **zero scoring disagreements**. Repeated evaluations are not independent training replications. The already completed raw replay matched seven CSVs and two receipts byte for byte and validated all 94 archive members by CRC. A separate live Colab rendering of all six core figures rehashed the underlying raw inputs; its exact `COLAB_FIGURE_RECEIPT.json` is also embedded. The archived runtime preflight passed response-identity checks. This release includes only `preflight_summary.json`, with aggregate status, matching counts and the excluded raw record's hash. The full receipt remains separate because it contains raw responses and token arrays. The summary has its own identity and is not the preparation-preflight receipt bound by `FREEZE.json`. Default execution verifies the saved summary and configuration; it does not repeat the raw preflight.'''),
        code('''print(json.dumps({
    'prior_raw_reanalysis': prior_reanalysis,
    'reporting_source_sha256': replay_receipt['reporting_source_sha256'],
    'replay_source_sha256': replay_receipt['replay_source_sha256'],
    'raw_files_reverified_this_invocation': replay_receipt['raw_files_reverified_this_invocation'],
    'model_calls': replay_receipt['model_calls'],
    'training_updates': replay_receipt['training_updates'],
    'new_statistical_resampling': replay_receipt['new_statistical_resampling'],
}, indent=2))'''),
        md('''## Optional: verify or repeat the completed raw analysis

This section is **disabled by default**. To use it, provide the exact `late_repair_completed_evidence_20261201.zip` archive (234,806,036 bytes; SHA-256 `346dde1f2c50430cedf75f3d10c40466ffde021aa5d8002deb5c341f5606b393`). Verification checks its hash and CRC, extracts into a fresh directory, and checks completed raw-file hashes against both receipts.

`REPEAT_FROZEN_ANALYSIS = True` reruns the immutable CPU analyzer on those saved responses and checks every output byte. It performs the same frozen statistical resampling, without model calls or training. Repeating the independent audit additionally requires the original source-evidence directory, including its hashed inputs and checkpoints, via `ORIGINAL_SOURCE_RUN`. No GPU is required and no files are downloaded. A separate guarded training utility exists in the release for future authorized reproduction, but is not invoked by this notebook.'''),
        code('''# @title Optional completed-evidence verification (off by default)
VERIFY_RAW_EVIDENCE = False
REPEAT_FROZEN_ANALYSIS = False
RAW_ARCHIVE = ''  # Path to the exact completed evidence ZIP, if supplied.
ORIGINAL_SOURCE_RUN = ''  # Optional original evidence directory for independent audit.
if VERIFY_RAW_EVIDENCE:
    if not RAW_ARCHIVE:
        raise ValueError('Supply the completed evidence archive before enabling raw verification.')
    RAW_RUN = replay.verify_raw_archive(RAW_ARCHIVE)
    renderer = replay.load_renderer(RELEASE)
    renderer.load_verified(RELEASE / 'analysis', RELEASE / 'analysis/independent_audit.json', RAW_RUN)
    print('Archive CRC and all raw response/source hashes verified against the completed receipts.')
    if REPEAT_FROZEN_ANALYSIS:
        reanalysis_out, reanalysis_receipt = replay.reanalyze_raw(
            RELEASE, RAW_RUN, source_run=ORIGINAL_SOURCE_RUN or None)
        print(json.dumps(reanalysis_receipt, indent=2))
elif REPEAT_FROZEN_ANALYSIS:
    raise ValueError('Enable raw verification before requesting a fresh CPU reanalysis.')
else:
    print('Optional raw verification/reanalysis skipped. Displayed results use the verified completed tables.')'''),
    ]
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.12'},
        'colab': {'name': 'Completed_RLVR_Results.ipynb', 'provenance': []},
    }, 'cells': cells}
    for i, cell in enumerate(cells):
        cell['id'] = f'completed-{i:02d}'
    (ROOT / 'Completed_RLVR_Results.ipynb').write_text(json.dumps(notebook, indent=1) + '\n')
    launch = setup + '\n' + render + '\nfor name in replay.FIGURES:\n    display_figure(FIGURES / (name + ".png"))\nprint("Reporting source SHA-256:", replay_receipt["reporting_source_sha256"])\nprint("All six complete figures rendered from verified saved tables; no model calls or training.")\n'
    (ROOT / 'rlvr_results_cell.py').write_text(launch)
    return notebook


def execute(notebook):
    """Execute the literal notebook cells and capture standard rich MIME outputs."""
    import IPython.display
    namespace = {'__name__': '__main__'}
    original_display = IPython.display.display
    execution = []
    counter = 0
    started = datetime.now(timezone.utc).isoformat()
    try:
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code':
                continue
            counter += 1
            cell['execution_count'] = counter
            outputs = []
            stream = io.StringIO()
            def flush():
                text = stream.getvalue()
                if text:
                    outputs.append({'output_type': 'stream', 'name': 'stdout', 'text': text})
                    stream.seek(0); stream.truncate(0)
            def capture_display(*objects, **kwargs):
                flush()
                for obj in objects:
                    if hasattr(obj, '_repr_mimebundle_'):
                        bundle = obj._repr_mimebundle_()
                        data, meta = bundle if isinstance(bundle, tuple) else (bundle, {})
                    elif hasattr(obj, '_repr_markdown_'):
                        data, meta = {'text/markdown': obj._repr_markdown_(), 'text/plain': repr(obj)}, {}
                    else:
                        data, meta = {'text/plain': str(obj)}, {}
                    outputs.append({'output_type': 'display_data', 'data': data, 'metadata': meta})
            IPython.display.display = capture_display
            before = time.monotonic()
            with redirect_stdout(stream), redirect_stderr(stream):
                exec(compile(cell['source'], f'notebook_cell_{counter}', 'exec'), namespace)
            flush()
            cell['outputs'] = outputs
            execution.append({'cell': counter, 'status': 'passed', 'seconds': round(time.monotonic()-before, 3), 'outputs': len(outputs)})
    finally:
        IPython.display.display = original_display
    path = ROOT / 'Completed_RLVR_Results.ipynb'
    path.write_text(json.dumps(notebook, indent=1) + '\n')
    receipt = {'status': 'all_default_cells_executed', 'started_utc': started, 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'execution_method': 'Literal Python cells executed sequentially with stdout and rich MIME display capture',
        'cells': execution, 'notebook_sha256': digest(path.read_bytes()), 'model_calls': 0, 'training_updates': 0,
        'new_statistical_resampling': 0, 'raw_files_reverified_this_invocation': False,
        'prior_completed_raw_reanalysis_embedded': True}
    (ROOT / 'notebook_execution_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'status': receipt['status'], 'code_cells': counter, 'notebook': str(path), 'bytes': path.stat().st_size}, indent=2))
    return namespace


if __name__ == '__main__':
    execute(build())
