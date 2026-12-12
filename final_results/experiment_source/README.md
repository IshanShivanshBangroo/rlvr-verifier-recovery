# Experiment source snapshots

These are the Python source files used for the completed optimizer counter control, its parent component-repair experiment and the final 1.5B endpoint evaluation. The six core model and training modules are included under `counter/parent_prepared/core_bundle/src/rlvr_recovery/`.

The snapshots are unchanged copies of the source archived with the experiments. Their own README files and protocols describe the original execution and validation requirements. They depend on the original prepared inputs, fixed configurations, source checkpoints, checkpoint identities and integrity records. Those private execution inputs and checkpoints are not included here. Running these files alone will therefore not reproduce GPU training or inference.

The complete public route for verifying the reported numbers and rebuilding the plots is [../analysis/](../analysis/), documented in the parent results README. Its `run_checks.py` uses the public saved arithmetic responses and requires no model download or GPU. The notebook at `../../notebooks/Final_Results.ipynb` runs that route.
