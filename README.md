# K-means seeding under a fixed computation budget

CSCI4734 Machine Learning, Fall 2026. CRN 10859, Team 1. Ayan Gurbanli, Kanan Hajiyev and Ilkin Hasanov.

## Run the presentation demo

Extract the ZIP and open a terminal in the directory containing this file. The project was tested with Python 3.13.5 on Windows. In a Python environment, run the commands below.

```sh
python -m pip install -r requirements.txt
python experiment.py --demo
```

The demo fits five methods to the same 480-point dataset with outliers. Add the seeding, Lloyd and unused counts in any row. The total is always 34,560. A pool of one means vanilla k-means++. Pools of two, four and eight use greedy candidate screening. The demo shows one replicate. The report averages 32 replicates per condition.

## Repeat the study

Use a new output directory for each study so the MLflow database records one batch. All data needed for the experiment are included.

```sh
python validate.py --out reproduced
python experiment.py --out reproduced
python analyze.py --out reproduced
```

The validator checks cached seed assignments against direct distances and matches the final centers, assignments and inertia against scikit-learn from identical initial centers. The experiment generates four synthetic geometries and runs each seed rule under two budgets. Separate UCI trials run greedy seeding to convergence for the correlation analysis. The analysis checks budget accounting, computes paired intervals and creates the report figures. Timings vary by machine.

## Inspect results

The submitted measurements are under `results/`. To browse the individual runs, start the local MLflow UI from the project directory and open the local address printed in the terminal.

```sh
mlflow ui --backend-store-uri sqlite:///results/tracking.db
```

| File | Contents |
|---|---|
| budgets.csv | 1,280 synthetic trials, with replicate, pool, cap, actual seed and refinement counts, unused budget, starts, converged starts, best SSE and seconds |
| yeast.csv and spambase.csv | 150 UCI trials each, with seed and final SSE, work counts, iterations and runtime |
| means.csv | Mean best SSE per point and mean distance allocation by condition |
| paired_intervals.csv | Pointwise 95% bootstrap intervals for each pool minus uniform, with subtraction within matched replicates |
| uci_summary.csv and timings.csv | Initial–final correlations and runtime summaries |
| sklearn_checks.csv | All 20 matched-initialization checks |
| tracking.db | SQLite MLflow store with one run per measured trial |
| geometries.png and uci_correlations.png | Report figures |

Synthetic data use independent replicate IDs 0–31. Matched conditions reuse Gaussian noise. Seeds derive from the integers in `experiment.py`. Identical iteration order within a budget pair makes the smaller cap a prefix of the larger one. The best score can come from any fully scored set of centers. The code checks the remaining allowance before each full seed set or Lloyd update.

## Sources and data licenses

- David Arthur and Sergei Vassilvitskii (2007). *k-means++: The Advantages of Careful Seeding*. [SODA paper](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf).
- Guillaume Carrière and Frédéric Cazals (2025). *Improved seeding strategies for k-means and k-GMM*. TMLR. The restricted reproduction follows the greedy branch of Figure S2 on two datasets with independent random streams. [Paper](https://openreview.net/forum?id=4Ut2YnekhN).
- Kenta Nakai and Paul Horton, original Yeast data documentation. The original feature and label file and names file are included. The scripts exclude labels and min–max scale the features in memory. [UCI Yeast](https://archive.ics.uci.edu/dataset/110/yeast) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Mark Hopkins, Erik Reeber, George Forman and Jaap Suermondt. Spambase (1999). The original data and names files are included. The scripts exclude the class label and min–max scale the 57 features in memory. [UCI Spambase](https://archive.ics.uci.edu/dataset/94/spambase) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

