# IEEE report

`main.tex` (IEEEtran conference format) + `figures/`. `ieee_report_overleaf.zip` contains both, ready to upload.

1. Go to https://www.overleaf.com (free account) -> New Project -> Upload Project -> choose `ieee_report_overleaf.zip`.
2. Overleaf compiles `main.tex` automatically (the `IEEEtran` class is built in). Download the PDF with the "Download PDF" button.
3. Replace the two `Member ... (Reg. No. TODO)` placeholders in the author block.
4. Check the page count: the handout asks for **4-6 pages**. If it comes out over 6, cut in this order:
   1. Table III (Recall@k) - keep its numbers in one sentence of Section IV-D.
   2. The demo section (VII) - one sentence is enough.
   3. Shrink Fig. 3 (Phase 1 block diagram) to `width=0.8\columnwidth`.
   4. Merge Table II (corpus and benchmark) into the text of Section IV-A.

Figures: `architecture.png` (online pipeline), `pipelines.png` (indexing + instruction-data pipelines),
`phase1_blocks.png` (Phase 1 block diagram) are drawn by `make_figures.py`; the loss curves and threshold
sweep are copied from `outputs/`. Every number in `main.tex` comes from files in this repository.

`make_figures.py` rebuilds `figures/` from the result plots in `outputs/` (needs matplotlib).
