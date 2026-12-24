# CTO-HF in-hospital mortality calculator

This repository contains the final Round 2 revision code and calculator for *BMC Medical Informatics and Decision Making*. The calculator estimates in-hospital mortality after angiography in patients with chronic total occlusion and heart failure.

**Research Use Only.** This exploratory calculator has no prospective impact validation. Do not use it to guide clinical decisions or ICU escalation.

## Calculator

[Open DynNomapp on shinyapps.io](https://cto-hf-death-nomogram.shinyapps.io/DynNomapp/)

The primary model is the five-variable L2-penalized logistic regression (`C = 1.0`) used in the seven-algorithm benchmark. It supersedes the Round 1 gradient boosting calculator. The Shiny app evaluates the closed-form equation without a serialized model.

In table order, standardize each input using the fixed means and standard deviations in `shiny_app/app.R`. The Center 1 linear predictor is `L = INTERCEPT_STD + sum(BETA_STD * z)`. Raw risk is `expit(L)`. Center 2 risk is `expit(-1.6170414468 + 0.4595328256 * L)`. The latter uses full-cohort local recalibration and should not be interpreted as independent external validation.

| Example | NYHA | NT-proBNP (pg/mL) | Creatinine (umol/L) | Recanalization | Hemoglobin (g/L) | Center 1 raw | Center 2 locally updated |
|---|---|---:|---:|---|---:|---:|---:|
| Reference | II | 1000 | 90 | No (0) | 130 | 4.43% | 4.62% |
| Low risk | II | 1200 | 72 | Yes (1) | 142 | 0.72% | 2.02% |
| High risk | IV | 6500 | 145 | No (0) | 102 | 48.34% | 16.14% |

The app opens with the high-risk example. Enter the reference values manually. Both estimates appear together in the summary.

To run `shiny_app/app.R` locally, start R at the repository root and run

```r
install.packages(c("shiny", "ggplot2"))
shiny::runApp("shiny_app")
```

## Reproducing the analysis

`Analysis_Code/run_r2_v2_analysis.py` runs the benchmark and validation analyses. The calculator runs independently. Full reproduction requires authorized access to the original prepared cohorts and a previous analysis result. These inputs are excluded from this repository.

1. In a local working copy of the script, replace the original absolute paths for `BASE_DIR` and `INT_DIR` with local directories.
2. Place `Training_1050_analysis.csv`, `Internal_validation_450_analysis.csv` and `External_validation_803_analysis.csv` in `BASE_DIR`. Preserve the original column names, coding, complete predictor set and binary outcome `DEATH`.
3. Place the original `revision_results.json` in `INT_DIR`. The script reads its `lasso_stability` entry when assembling the results. Use a separate output directory for each run to avoid overwriting prior outputs.
4. From the repository root, run the following commands in a Python 3 environment.

```sh
python -m pip install numpy pandas scipy
python Analysis_Code/run_r2_v2_analysis.py
```

The script sets the NumPy seed to 42 and writes `r2_v2_results.json` and `r2_v2_predictions.npz` to `INT_DIR`. Keep prediction files private.
