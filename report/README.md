# IEEE report

`main.tex` (IEEEtran conference format) + `figures/`. `ieee_report_overleaf.zip` contains both, ready to upload.

1. Go to https://www.overleaf.com (free account) -> New Project -> Upload Project -> choose `ieee_report_overleaf.zip`.
2. Overleaf compiles `main.tex` automatically (the `IEEEtran` class is built in). Download the PDF with the "Download PDF" button.
3. Replace the two `Member ... (Reg. No. TODO)` placeholders in the author block.
4. Check the page count: the handout asks for **4-6 pages**.

`make_figures.py` rebuilds `figures/` from the result plots in `outputs/` (needs matplotlib).
