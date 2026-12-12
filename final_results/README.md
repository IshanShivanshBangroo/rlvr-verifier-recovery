# Completed verifier recovery results

Ishan Shivansh Bangroo, IST 597-002, The Pennsylvania State University.

All experiments reported in the final report are complete. The completed experiments examine how retained weights and Adam state affect recovery after a systematic verifier error. The 0.5B and 1.5B optimizer studies each completed 450 repair rounds. The additional 1.5B counter control completed 180 rounds. The endpoint evaluation collected all 49,152 responses from six policies on 8,192 new addition questions.

## Findings

| Comparison | Estimate in percentage points | Paired 95% interval |
|---|---:|---:|
| 1.5B moments cleared versus retained, both counters reset, average repair accuracy after faulty training | +1.324 | [+0.727, +1.953] |
| Difference between that benefit after faulty and clean training | +1.389 | [+0.770, +2.040] |
| 1.5B full reset versus retention, final accuracy on new questions | +0.252 | [+0.081, +0.419] |
| 0.5B rollback versus continuation, final accuracy after 30 new rounds at the later correction | -1.628 | [-2.246, -1.025] |
| 0.5B rollback versus continuation, matched retained rounds on a separate question set | -0.146 | [-0.749, +0.456] |

The intervals resample questions and condition on three training histories at each model size. The larger fresh panel evaluates the same six final policies. One of the three 1.5B histories declined under full reset. The positive average does not establish an improvement for every training run. The matched-depth comparison and the equal-new-round comparison use separate question sets.

## Reproduce the numerical results and figures

Open [the completed-results notebook](../notebooks/Final_Results.ipynb) in Colab and run its cells in a CPU runtime. It automatically downloads the public analysis package. No private upload or GPU is required.

For a local checkout, run these commands from the repository root.

```bash
python -m pip install -r final_results/analysis/requirements.txt
python -B final_results/analysis/run_checks.py --plots rebuilt_figures
```

The public [analysis package](analysis/) includes saved arithmetic responses, paired question vectors and the source settings and integrity records needed for these checks. The [aggregate tables](summaries/) provide a shorter view of the completed estimates. Use a new output directory for every figure build.

The checks rescore 368,640 evaluation responses, reproduce 100 original contrasts with both bootstrap bounds, check the fresh endpoint estimate, examine the 1,080 optimizer repair rounds and rebuild seven vector figures. The fresh endpoint uses 19,999 bootstrap resamples and is evaluated separately from the original question panel. [COMPLETION.md](COMPLETION.md) lists each completed component and its supporting files.

The notebook verifies saved results and does not repeat GPU training or inference. The [experiment source snapshots](experiment_source/README.md) make the original implementations inspectable. Source checkpoints and operational recovery archives remain excluded. Limitations about sample size and generalization describe the completed evidence's scope.

## Figure files

The PDF files are vector originals. PNG files are previews generated from those same PDFs. The figure numbers match the conference report.

### Figure 1. Optimizer moment and counter comparison

[Vector PDF](figures/01_optimizer.pdf)

![Optimizer moment and counter comparison](figures/01_optimizer.png)

### Figure 2. Starting correctness and the optimizer interaction

[Vector PDF](figures/02_sources.pdf)

![Starting correctness and the optimizer interaction](figures/02_sources.png)

### Figure 3. Final 1.5B accuracy on new questions

[Vector PDF](figures/03_endpoint.pdf)

![Final 1.5B accuracy on new questions](figures/03_endpoint.png)

### Figure 4. Late correction and checkpoint rollback

[Vector PDF](figures/04_rollback.pdf)

![Late correction and checkpoint rollback](figures/04_rollback.png)

### Figure 5. Six arithmetic task checks

[Vector PDF](figures/05_arithmetic.pdf)

![Six arithmetic task checks](figures/05_arithmetic.png)

### Figure 6. False rewards and group advantage

[Vector PDF](figures/06_advantage.pdf)

![False rewards and group advantage](figures/06_advantage.png)

### Figure 7. Retained training and additional work

[Vector PDF](figures/07_budget.pdf)

![Retained training and additional work](figures/07_budget.png)

