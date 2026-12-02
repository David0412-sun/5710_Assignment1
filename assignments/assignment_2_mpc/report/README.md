# Assignment 2 report

`assignment_2_report.tex` is the editable English report. It follows the
Assignment 1 Group 11 author details and A4, single-column Times/Courier style.
The required written answers are Tables 1 and 2, the derivation leading to
Table 1, and the explicit linear ZMP inequality in Section 3.

## Build the PDF

From this directory, with a LaTeX distribution installed:

```bash
pdflatex -interaction=nonstopmode -halt-on-error assignment_2_report.tex
pdflatex -interaction=nonstopmode -halt-on-error assignment_2_report.tex
```

Alternatively:

```bash
tectonic assignment_2_report.tex
```

The report uses standard LaTeX packages and the supplied vector figure
`assets/speed_tracking.pdf`. It has no external bibliography or generated
TeX input dependencies. The checked final PDF is stored in the project at
`output/pdf/assignment_2_report_group_11.pdf`.

## Figure and recorded evidence

`plot_results.py` regenerates both the vector PDF and PNG figure using
Matplotlib and NumPy. From the project root:

```bash
conda activate fingervip
OPENBLAS_NUM_THREADS=1 python \
  assignments/assignment_2_mpc/report/plot_results.py
```

Before plotting, the script recomputes the planned and measured RMSE values
from the existing CSV files and compares them with the corresponding JSON.
It uses the same 28-sample trailing average and settling masks as the controller.
The figure displays all transient samples, including those excluded from scoring.
It does not run a new simulation or alter the saved results.

Report data comes from `../outputs/mpc/` (constant target, 12 s) and
`../outputs/speed_schedule/` (scheduled target, 14 s). Submit the two result
files from `mpc` together if using the constant run described in the report.
ZMP excursion and fall status are recorded simulation summaries, not quantities
independently reconstructed from the CSV.

The source archive preserves the `report/` and `outputs/` directory structure
so that both compilation and figure regeneration work after extraction.
