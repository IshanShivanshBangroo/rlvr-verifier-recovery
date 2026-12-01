# Paper rendering

From the repository root, install ReportLab, Pillow and PyMuPDF in the existing Python environment and run `python paper/render_source/render_paper.py`. The default source is `paper/RLVR_Verifier_Study.md`; the PDF and a portable Markdown copy are written under `deliverables/`. Figure inputs are under `paper/figures/`. Render receipts are saved under `paper/validation/` and page images under `tmp/pdfs/`.

The completed three-panel trajectory figure can be rebuilt with `python paper/figures/render_completed_trajectories.py`; it reads the verified CSV and reuses its saved point validation. It makes no model calls or training updates.
