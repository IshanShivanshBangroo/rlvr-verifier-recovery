# Analysis source

These Python files provide the statistical calculations and figure rendering used for the completed report. They are unchanged copies of the verified analysis implementations. Their relative imports and input paths expect the full private analysis package, which also contains the saved responses, question-level vectors and integrity manifest.

This public folder contains source code only. It cannot run independently. The [Colab notebook](../../notebooks/Final_Results.ipynb) accepts the private analysis ZIP, checks its exact SHA-256 and runs the complete package. The [public summary tables](../summaries/) provide aggregate rates and contrasts without individual responses or question vectors.
