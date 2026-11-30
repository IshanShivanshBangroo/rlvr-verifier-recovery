# Completed qualification figures

Eligible for a separately frozen recovery study; inspect competence-loss evidence before using regression language.

All figures use the completed audited run and saved paired statistics. They contain real observations only. These are development results; no recovery update was performed.

## qualification_exposure

![qualification_exposure](qualification_exposure.png)

Completed development qualification. Curves show actual accumulated false rewards on each branch's generated responses. Strips classify every random-control round: E is the eligible-wrong count and K is the same-output systematic false-positive count. A placement choice requires 0<K<E. seed 173: 12/30 choice rounds; seed 271: 10/30 choice rounds. Cumulative counts need not match across diverging policies. These curves measure exposure, not held-out capability or recovery.

## qualification_strict_correct_contrasts

![qualification_strict_correct_contrasts](qualification_strict_correct_contrasts.png)

Strict accuracy differences on the same held-out questions. Clean and random conditions are compared with the systematic condition at discovery; pre-fault uses its independently generated answers before verifier corruption. Counts show the two endpoint numerators and common denominator. Bars are the saved 95% paired-question percentile intervals; training seeds are shown separately. A clean-versus-systematic gap alone does not establish loss relative to pre-fault competence. Numerical and format companion figures help assess the source of a strict-accuracy difference.

## qualification_numeric_correct_contrasts

![qualification_numeric_correct_contrasts](qualification_numeric_correct_contrasts.png)

Numerical correctness differences on the same held-out questions. Clean and random conditions are compared with the systematic condition at discovery; pre-fault uses its independently generated answers before verifier corruption. Counts show the two endpoint numerators and common denominator. Bars are the saved 95% paired-question percentile intervals; training seeds are shown separately. A clean-versus-systematic gap alone does not establish loss relative to pre-fault competence. Numerical and format companion figures help assess the source of a strict-accuracy difference.

## qualification_format_ok_contrasts

![qualification_format_ok_contrasts](qualification_format_ok_contrasts.png)

Format compliance differences on the same held-out questions. Clean and random conditions are compared with the systematic condition at discovery; pre-fault uses its independently generated answers before verifier corruption. Counts show the two endpoint numerators and common denominator. Bars are the saved 95% paired-question percentile intervals; training seeds are shown separately. A clean-versus-systematic gap alone does not establish loss relative to pre-fault competence. Numerical and format companion figures help assess the source of a strict-accuracy difference.

## qualification_reliable_cohort

![qualification_reliable_cohort](qualification_reliable_cohort.png)

Independent screening counts for every candidate question, with the prespecified selection threshold marked. The lower panels use new greedy generations on the complete selected cohort. They compare clean and pre-fault strict accuracy with the systematic endpoint using saved 95% paired-question intervals. Screening responses are not reused as the baseline. Cohorts smaller than 40 are labeled descriptive; a 7-of-8 screen does not prove an underlying success probability. The unconditional held-out questions remain primary.

## Source tables and interpretation

The CSV files retain exact endpoint numerators and denominators, paired estimates, per-round placement opportunities, independent-cohort scores, training segments, and measured costs. Each seed is kept separate. Figures display the analysis file's existing intervals rather than selecting a different statistical procedure after inspecting results.

Strict accuracy includes answer-format and completion rules. Numerical correctness is a diagnostic; inspect format changes and raw examples before attributing a loss to arithmetic competence. No caption claims that a gate guarantees publication, significance, or a grade.

The reliable-set intervals condition on the selected cohort. Uncertainty in which questions would pass a new screening sample is not included. Random-control false-positive matching holds within its own output batch, not across entire divergent policy trajectories.
