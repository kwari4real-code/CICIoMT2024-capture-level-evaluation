https://doi.org/10.5281/zenodo.24692462
# Capture-level evaluation of intrusion detectors on CICIoMT2024

Code, split definitions and results for the article

> M. I. Kwari, N. Rajkumar, C. Selvarathi and M. T. Jiru, "Impact of Data Splitting Strategies and Capture-Level Data Leakage on Performance Overestimation in Machine Learning-Based Intrusion Detection for IoMT Networks", *Discover Artificial Intelligence* (under review).

The study measures how far random row-level splits overestimate the performance of intrusion detectors on captures not seen in training, using the Wi-Fi/MQTT feature files of CICIoMT2024 (72 captures, 8,775,013 rows). Eight detectors (a one-feature rule, a linear SVM, CatBoost, CatBoost with lagged features, an MLP, an FT-Transformer, a TCN and a CNN–BiLSTM) are compared under random, deduplicated, capture-held-out and within-capture temporal splits and a grouped control inside the official training pool, with a capture-level cluster bootstrap for uncertainty.

## Repository contents

| Path | Content |
|---|---|
| `notebook/CICIoMT2024_capture_level_evaluation.ipynb` | Complete experiment in eight cells (Google Colab) |
| `release/file_to_class_mapping_and_sampling.csv` | Every capture file with its partition, class, attack type, full row count and the rows kept at each data level |
| `release/rows_cap5k.csv.gz` | Every row of the main data level (5,000 rows per capture): source file, row index in the released CSV, labels, segment and group |
| `release/splits/` | Training, validation and test row positions (into `rows_cap5k.csv.gz`) for every split, fold and seed |
| `release/settings.json` | Configuration, seeds, search budget and selected hyperparameters |
| `results/C1R_all_tables.xlsx` | All result tables in one workbook (Supplementary File 1 of the article) |
| `results/tables/` | The same tables as CSV files |
| `results/manifest.json` | Configuration, feature list, selected hyperparameters, software versions, hardware and SHA-256 hashes of all outputs |
| `results/figures_notebook/` | Figures produced by Cell 7 of the notebook |
| `figures/` | The twelve figures of the article (PNG, 600 dpi, and PDF) |
| `scripts/make_figures.py` | Redraws Figs. 1–4, 6, 7 and 10 of the article from `results/tables` |
| `requirements.txt` | Package versions |

## Table naming

| Prefix | Content |
|---|---|
| A1–A5 | File inventory, split sizes, group definition, hyperparameter search, device of every run |
| B1–B8 | Duplicate audits (including exact duplicates at full precision, `B1b`), label conflicts, class distribution, grouped adversarial validation, single-feature and permutation-importance probes, per-capture feature medians |
| C1 | Every individual run with all metrics |
| T1–T11 | Metrics by split, gaps with capture-level intervals, per-capture results, grouped control, rank probabilities, decomposition, per-class and per-attack recall, 19-class model, ablations, data-level sensitivity |

## Data

The CICIoMT2024 dataset is available from the Canadian Institute for Cybersecurity, University of New Brunswick: https://www.unb.ca/cic/datasets/iomt-dataset-2024.html. The CSV files are not redistributed here. The study uses the Wi-Fi/MQTT feature files (51 training and 21 test files). Place them in `MyDrive/IoMT_IDPS/data/CICIoMT2024/CSV/train/` and `.../test/`, or change `DATA_ROOT` in Cell 1 of the notebook.

The main data level keeps, for a file with *n* rows, the rows floor(*j*(*n* − 1)/(*K* − 1)), *j* = 0, …, *K* − 1, with *K* = 5,000 (all rows when *n* ≤ *K*). The same rule with *K* = 20,000 and the full files give the two sensitivity levels.

## Reproducing the results

1. Open the notebook in Google Colab and keep `RUN_NAME='rev01'` in Cell 1.
2. Run all cells. Every finished unit (file cache, data level, tuning trial, model run, probe) is checkpointed to Google Drive, so an interrupted run resumes where it stopped.
3. The notebook runs on CPU or GPU runtimes. Each model has a preferred device, and a session runs the units that suit its runtime first and the remaining units at the end of Cell 6. The device of every run is recorded in table A5.
4. Cells 7 and 8 write the tables, figures, `manifest.json` and the release package to `MyDrive/IoMT_IDPS/runs/C1R/rev01/`.

The reported run used a Tesla T4 GPU and Colab CPU runtimes and took about 25 to 30 hours of compute in total. S4R and S4G were run with seeds 0 to 2; split files for seeds 3 and 4 are included for completeness. To redraw the article figures from the tables, run `python scripts/make_figures.py`.

## Software

Python 3.13; see `requirements.txt` and `results/manifest.json` for the exact package versions.

## Citation

Please cite the article (details will be updated on publication) and this repository (see `CITATION.cff`).

## Licence

Code: MIT licence (`LICENSE`). Result tables, split definitions and figures: Creative Commons Attribution 4.0 International (CC BY 4.0).
