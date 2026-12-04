# Retained training and repair prediction

This package is prepared and software-tested. No fresh model results have been collected. On 2 December 2026, the existing Colab notebook reported that no GPU backend was available. The submitted poster and completed findings remain unchanged.

The work addresses three missing pieces: a clean round-35 reference, a comparison at the same retained rollout depth, and a predictor tested on independent histories. The broader saved-checkpoint panel checks six arithmetic tasks. Its scope and limits are fixed in [protocol.md](protocol.md).

| Package | Fixed work | Current status |
| --- | --- | --- |
| `prepared_evaluation_v2` | 81 saved states across six tasks, plus clean35 on the old late holdout; 68,352 responses | Inference pending |
| `prepared_matched_v4` | Three rollback35 states, 60 more correct rounds each; 180 rounds and 11,520 sampled responses | Qualification and training pending |
| Attached matched evaluation | 21 new states and six clean/continuation comparators on spread, plus 2,048 primary addition questions at nine final states; 39,168 responses | Depends on completed training |
| `prepared_predictor` | 36 new histories, 24 development and 12 held-out; 7,740 rounds | Qualification and collection pending |

Matched retained rounds do not mean equal optimizer updates, tokens or time. The matched study still uses the three selected old histories. The predictor requires genuinely new trained states; software fixtures and the old histories are not evidence that it works.

## Start when a T4 is available

Open [Retained_Training_Colab.ipynb](Retained_Training_Colab.ipynb). After installation, a fresh-process check compares Python, package versions, CUDA and GPU with the frozen evaluation metadata before qualification or training. The notebook finds the original archives by size and SHA-256, restores the latest verified backup if the local run is absent, runs discarded-update qualification, then runs the fixed retained-depth continuation. It stops on a failed qualification or changed runtime. Separate cells run and audit the 39,168-response matched evaluation and the 68,352-response saved-checkpoint panel, then analyze each in its own persistent directory.

The current matched preparation is `prepared_matched_v4`. Historical freeze records preserve earlier pre-inference preparations; the privately supplied bundle contains the latest bulk inputs. Recovery changes leave the training schedule unchanged. Version 4 additionally binds the separately amended 2,048-question primary endpoint, with the 128-question six-task panel retained for spread. None has executed a scientific model call. Exact freeze identities are in [EXECUTION_STATUS.json](EXECUTION_STATUS.json).

The notebook includes the saved clean35 reference and six-task panel; their full specification is in [EVALUATION.md](EVALUATION.md). For new independent sources, development-only fitting, a sealed held-out test and independent raw-response auditing, follow [COLLECTION.md](COLLECTION.md). The prepared inputs remain in a private, separately supplied bundle. `bootstrap_prepared.py` requires `--archive /private/path/research-extension-prepared.zip` and verifies the original size and SHA-256 in the unchanged `PREPARED_BUNDLE.json`. Its historical URL is an identity record only; no public download is attempted. In Colab, place the archive in `/content/drive/MyDrive/RLVR_Verifier_Recovery`, the study directory, or `/content`, or set `PREPARED_ARCHIVE` to another private local path in the setup cell. The notebook stops before dependency installation, qualification or scientific execution if the archive is missing, and revalidates its bytes and extracted inputs on every setup run. The archive is not included in the repository. The bundle contains no checkpoint tensor file. Before predictor qualification, `launch_colab.py materialize-predictor` restores the declared disposable source from the verified original Drive archive. New scientific histories still use fresh initialization.

## Time and evidence

Historical T4 timing gives about 41 minutes of training for the matched-depth extension before evaluation and storage costs. The full independent-history matrix needs about 29.5 training hours and 38.4 evaluation hours at the old batch-16 timing, before checkpoint and backup overhead. These are planning estimates from a different run, not current measurements or completion promises.

The six-task saved panel has 128 questions per task. The matched primary endpoint uses a separate fresh set of 2,048 addition questions per final policy. More questions improve conditional precision but cannot replace independent histories. Report the uncertainty and all task outcomes. An inconclusive interval does not establish absence of spread. The predictor's 12 held-out histories may also remain inconclusive, and its scope is one model and two specified faults.

A completed training marker is not a completed scientific result. Independent scoring, source-hash checks and full declared coverage must pass before findings are added to the site. Null, negative and technical-failure outcomes remain part of the record.

## Validation

The final integrated CPU suite ran 72 tests: 71 passed and one optional archive test was skipped. Real-archive materialization was checked separately. Coverage includes checkpoint-interruption recovery, complete synthetic training audits, and raw-record export through predictor fitting and sealed held-out evaluation. These checks made no actual model calls.

```bash
python -m unittest discover -s studies/retained_training_extension_20261202 -p 'test*.py' -v
```
