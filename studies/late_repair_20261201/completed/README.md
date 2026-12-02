# Completed late-repair results

The completed follow-up retained all 12 trajectories and passed independent exact scoring of 147,456 evaluation responses and 23,040 training responses with zero disagreements. The frozen CPU analysis and audit were replayed in the completed Colab runtime; all seven CSVs and both receipts matched byte for byte. See `reproduction/run_proof/REANALYSIS_VERIFIED.json`.

Corrected continuation finished 1.628 percentage points above full-state rollback in mean strict addition accuracy after 30 further rounds. For the prespecified rollback-minus-continuation contrast, the conditional question-bootstrap interval is [−2.246, −1.025] points; the conservative Hoeffding interval is [−7.630, 4.374]. Rollback had the smaller time-averaged deficit and earlier operational recovery. These estimates concern three selected existing histories, not a population of new training seeds.

## Open the notebook

`Completed_RLVR_Results.ipynb` is self-contained. Open it in Colab or Jupyter and run all cells on a CPU runtime. Default execution verifies the embedded exact tables, frozen source and receipts, then recreates six core figures and two exploratory diagnostics without network calls, model calls, training or new statistical resampling. Its saved outputs were executed locally; `notebook_execution_receipt.json` records that execution. The prior raw Colab replay is a distinct receipt, and the notebook labels the distinction.

The notebook retains the original study's primary estimate (+0.146 points, interval [−0.456, +0.749]) separately. Different intervention timing and held-out identities prevent treating the two studies as independent replications or pooling their estimates.

## Download individual figures

The exports below preserve every full figure. The first six use the frozen analysis tables; the final two are explicitly post-run exploratory diagnostics. Their render receipts are included alongside the files. The diagnostic receipt also records SVG output generated during rendering; this release distributes PNG and PDF exports.

| Figure | PNG | PDF |
| --- | --- | --- |
| Mean addition trajectories | [PNG](figures/aggregate_addition_trajectory.png) | [PDF](figures/aggregate_addition_trajectory.pdf) |
| Fixed addition endpoint | [PNG](figures/primary_endpoint.png) | [PDF](figures/primary_endpoint.pdf) |
| Individual addition trajectories | [PNG](figures/addition_trajectories.png) | [PDF](figures/addition_trajectories.pdf) |
| Time-averaged deficits | [PNG](figures/time_averaged_deficits.png) | [PDF](figures/time_averaged_deficits.pdf) |
| Operational recovery timeline | [PNG](figures/operational_recovery_timeline.png) | [PDF](figures/operational_recovery_timeline.pdf) |
| Measured incremental costs | [PNG](figures/measured_costs.png) | [PDF](figures/measured_costs.pdf) |
| Accuracy against training tokens, exploratory | [PNG](diagnostic_figures/accuracy_by_training_tokens.png) | [PDF](diagnostic_figures/accuracy_by_training_tokens.pdf) |
| Reward and training correctness, exploratory | [PNG](diagnostic_figures/reward_vs_training_correctness.png) | [PDF](diagnostic_figures/reward_vs_training_correctness.pdf) |

## Run the source directly

Requires Python 3.10+, NumPy and Matplotlib. IPython is needed only for notebook display. No GPU or training libraries are required.

```bash
python portable_replay.py --out /path/to/new/figure_directory
```

The default run verifies `payload_manifest.json`, all seven CSVs against the completed raw-reanalysis proof, frozen CPU source hashes and table consistency. It writes six core PNG/PDF figures and two separately labeled exploratory diagnostic figures, a detailed Markdown results report and `replay_receipt.json`. Use a fresh output directory.

`rlvr_results_cell.py` embeds the same source and exact evidence in one Colab cell. It renders and displays all six complete core figures. `build_notebook.py` rebuilds the embedded payload, launch cell and notebook and executes every default Python cell, capturing standard rich outputs.

## Optional completed raw verification and reanalysis

The large raw archive is separate from this source release. Its exact identity is:

- Name: `late_repair_completed_evidence_20261201.zip`
- Bytes: `234806036`
- SHA-256: `346dde1f2c50430cedf75f3d10c40466ffde021aa5d8002deb5c341f5606b393`

```bash
python portable_replay.py --raw-archive /path/to/late_repair_completed_evidence_20261201.zip --out /path/to/new/figure_directory --reanalyze
```

This checks the archive hash and CRC, validates extraction paths, rehashes the completed run against the receipts, then runs the unchanged frozen CPU analyzer. The analyzer repeats the prespecified 19,999-draw question bootstrap and checks its seven tables and analysis receipt byte for byte. It does not query or train a model. To repeat independent scoring as well, supply `--source-run /path/to/original/evidence_directory`; that directory must include all original files/checkpoints hashed by the freeze. An already-extracted completed run can be supplied with `--raw-run` instead of the ZIP.

The notebook exposes these same options in its disabled final section. A separate guarded training utility in `reproduction` is for future authorized work and is never invoked by the default replay or notebook.

## Scientific and code provenance

- Frozen protocol commit: `140fe209a2fe4c01e720cf929d9f1719bc8dbd39`.
- Preparation SHA-256: `a0eb806f8d3cc9dd4a098d8a7eeadea0b0f022f59d517cb7a08d94b63b3c0f79`.
- `analysis/`: seven exact completed CSVs, completed analysis receipt, independent audit and completion receipt.
- `frozen_analysis/`: byte-identical CPU analyzer, audit, independent scorer and protocol. These files are unchanged copies, checked against `FREEZE.json`.
- `render_followup.py` and `portable_replay.py`: post-run display/replay utilities. They do not change frozen endpoints or analysis.
- `reproduction/run_proof/`: original completed-run manifest, configuration, freeze, live reanalysis proof, the historical runtime preflight summary, and the [recovered full runtime preflight](reproduction/run_proof/preflight.json). The full receipt was recovered from the preserved completed archive without altering its bytes and matches the earlier recorded SHA-256. The summary retains its original exclusion wording as release history. The [recovery record](../../../docs/PREFLIGHT_RECOVERY_20261201.json) records the archive and member checks. The distinct preparation-preflight hash in `FREEZE.json` is unchanged.
- `original_study/primary_endpoint.csv`: exact earlier primary table, retained separately.
- `payload_manifest.json`: exact hashes and sizes of embedded assets.

The two post-run exploratory plots show held-out accuracy against cumulative training tokens and reward acceptance against strict correctness on the same training responses. Their exact 48-row and 360-row tables, exporter and receipts are included separately from the frozen seven-table analysis.

The six core plots show the aggregate addition trajectory, fixed primary endpoint, individual histories, time-averaged deficits, the three-check recovery timeline, and measured incremental costs. Faint aggregate lines show individual histories rather than an invented uncertainty band. Operational recovery is distinct from equivalence or permanent recovery. Equal rollout counts do not imply equal computation.
