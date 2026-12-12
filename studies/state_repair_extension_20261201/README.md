# Completed optimizer-state comparison

The final-report experiments are complete and independently audited. The 0.5B five-arm comparison completed 450 repair rounds and 46,080 evaluations across three histories. The separate 1.5B experiment and its additional counter control are also complete.

The five arms compare full reset and retention after clean and faulty rewards, together with early clean weights and fresh Adam. At 0.5B, full reset improved average addition accuracy over the repair period by 2.170 percentage points, with paired interval [1.237, 3.125]. The original final-accuracy difference was 1.042 points, with interval [-0.195, 2.279], so that endpoint did not establish a positive difference. The report retains both outcomes.

[Completed results and figures](../../final_results/) · [0.5B result tables](../../final_results/analysis/tables/reset_05B/) · [Frozen protocol](prepared_v2/source_bundle/protocol.md) · [Public analysis](../../final_results/analysis/)

The preparation directories retain the earlier protocols and software checks. Their dated execution notes describe those earlier stages. The completed report evaluates the optimizer intervention and its limits.
