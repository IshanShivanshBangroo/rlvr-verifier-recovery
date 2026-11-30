# Precision plan for a future recovery experiment

This addendum applies only to a future confirmatory recovery experiment. It does not change the running two-seed qualification, its sample sizes, thresholds, or fixed 30-round fault window. The qualification protocol and the uploaded T4 package remain preserved under their original hashes.

## The endpoint that needs precision

The proposed primary endpoint is the difference between full-state rollback and verifier correction after 30 post-discovery rollout rounds, measured on the same held-out addition questions within each training seed. Subtraction is the prespecified adjacent-task outcome. A clean-versus-faulty comparison in the qualification is a different contrast. Its observed discordance rate does not bound the future rollback-versus-correction discordance rate.

Consequently, the `precision_planning` proxy in the qualification analyzer is descriptive development information only. It must not be used to justify a five-percentage-point precision claim for the future primary endpoint. This addendum supersedes that sample-size selection suggestion in `NEXT_STUDY_DESIGN.md`; it does not revise any qualification result.

## Conservative planning choice

For each question, define the paired difference `D` as rollback correctness minus verifier-correction correctness. Then `D` takes values -1, 0 or 1, so its variance is at most 1. Under independent sampling of question operand pairs, a conservative normal-approximation calculation for a 0.05 half-width is:

```text
n >= ceil(1.959963984540054^2 / 0.05^2) = 1537
```

Use **2,048 held-out addition questions and 2,048 held-out subtraction questions per seed**, selected and frozen before running the recovery experiment. Questions may be shared across training seeds to permit paired descriptions, but responses from different seeds must not be pooled as independent question observations. There must be at least three fresh training seeds.

This is a conservative planning calculation for sampling uncertainty over questions within a trained seed. It does not guarantee the width or coverage of every realized confidence interval. It does not resolve uncertainty over the population of training seeds, model families, task domains or fault patterns. The final report must give the actual paired intervals and all seed-specific results.

If free compute cannot support this size, there are two defensible options: run a separately specified planning pilot that measures the actual rollback-versus-correction contrast, or report the precision attainable with a smaller study. A smaller study must not claim the planned five-point precision simply because the qualification's clean-versus-faulty discordance was small. Do not inspect final-test results and then increase the sample until a preferred conclusion appears.

## Requirements before preparation

1. The entire qualification must be complete and independently audited.
2. Every declared qualification gate must pass in both seeds, including adequate actual exposure and informative random placement. A passed legacy deficit gate alone is insufficient.
3. The calibration compatibility export must preserve the original raw records and source hashes. It is a metadata adapter, not another experiment.
4. Freeze a new configuration with the same scientific model, prompt, fault, sampling, LoRA and optimizer settings; use fresh data and training seeds, five conditions and a 30-round recovery window.
5. Check every proposed operand pair against all supplied development identities, including failed and calibration attempts. Do not select questions using future model answers.

`scripts/prepare_qualified_research.py` provides the guarded preparation path for the conservative 2,048-question choice. It recomputes the qualification analysis, verifies the prior-identity separation and calls the unchanged legacy preparation code only after the stronger gates pass. It produces a frozen preparation bundle; it does not launch training or manufacture results.
