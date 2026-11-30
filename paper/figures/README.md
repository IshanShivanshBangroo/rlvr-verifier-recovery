# Figure source data

The paper's two training figures have exact CSV source tables and the original data-audit program. To redraw those plots without loading large training archives, run `python paper/figures/render_from_tables.py --out redrawn_training_figures` from the repository root. It checks each input-table SHA-256 against the original provenance receipt. Redrawing is not a substitute for the independent numerical audit.

The original `build_interim_figures.py` additionally reconstructs all six paired intervals from complete raw training evidence. It requires the preserved complete study workspace and accepts `--root PATH_TO_WORKSPACE`; the large T4 archives are listed in `docs/EVIDENCE_ARCHIVES.md`. It does not resume training or make model calls.

The cross-model figure's source and complete data are under `studies/verifier_susceptibility_20261130/analysis_v2/`; the parser figure's source and data are under that study's `parser_sensitivity/`. The selected provider-setting diagnostic has a separate supplemental figure under `reasoning_sensitivity/analysis/figure/`.
