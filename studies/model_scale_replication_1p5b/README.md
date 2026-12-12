# Completed 1.5B model comparison

The final-report experiments are complete and independently audited. The study used three Qwen2.5-1.5B-Instruct histories with seeds 21173, 21271 and 21379.

- The five-arm optimizer comparison completed 450 repair rounds and 46,080 evaluations.
- The counter-reset control completed another 180 repair rounds and 18,432 evaluations.
- The separate endpoint panel completed 49,152 evaluations across six policies and 8,192 new questions.

Clearing both moments at restarted counters increased average repair accuracy after faulty rewards by 1.324 percentage points. Its benefit exceeded the benefit after clean rewards by 1.389 points, with a paired 95% interval of [0.770, 2.040]. On the new endpoint panel, full reset improved average final accuracy over retaining Adam by 0.252 points, with interval [0.081, 0.419]. One of three histories declined. These intervals condition on the trained histories.

[Completed results and figures](../../final_results/) · [Completion record](../../final_results/COMPLETION.md) · [Full public evidence](../../final_results/analysis/) · [Colab notebook](../../notebooks/Final_Results.ipynb)

The remaining files in this directory preserve the original preparation and execution records. Their dated status statements describe those earlier stages.
