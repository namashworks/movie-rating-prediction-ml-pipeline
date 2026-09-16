# Movie Box-Office Classification

Compare **Random Forest** and **Gradient Boosting** classifiers using scikit-learn pipelines that combine numeric and categorical preprocessing. This notebook explores binary `box_office_hit` classification and how class imbalance affects model evaluation.

[Read the notebook](Movie_predictor.ipynb) · [Inspect the dataset](movies_100k.csv)

**Status:** an exploratory data science project. The repository contains a notebook and a bundled CSV; it does not include a deployed prediction service. Despite the repository name, the implemented target is a binary box-office-hit label, rather than a numerical movie rating.

## What the project demonstrates

- Composing `Pipeline` and `ColumnTransformer` for mixed-type tabular data.
- Fitting imputation, scaling, and encoding inside the estimator pipeline.
- Comparing two tree-based classifiers on the same training and test split.
- Inspecting per-class precision, recall, F1, and confusion matrices alongside accuracy.

## Data and prediction task

[`movies_100k.csv`](movies_100k.csv) contains **100,000 rows and 11 columns**. The notebook removes the identifiers, uses eight input features, and predicts `box_office_hit`.

| Role | Columns |
| --- | --- |
| Excluded identifiers | `movie_id`, `title` |
| Categorical feature | `genre` |
| Numeric features | `budget_million`, `director_score`, `runtime_minutes`, `cast_popularity`, `release_month`, `marketing_spend`, `is_sequel` |
| Binary target | `box_office_hit` |

The bundled file contains 89,376 rows labeled `0` and 10,624 labeled `1`: approximately **89.4% / 10.6%**. A classifier that always predicts the majority class would therefore achieve approximately 89.4% accuracy on this complete dataset without detecting a single positive case. This is a dataset-level reference, not a measured test-set baseline.

**Provenance is not documented.** The repository does not identify the data source, collection or generation method, usage terms, label-generation rule, or definition of a box-office “hit.” These records should not be presented as verified industry observations, and the results do not establish performance on real future releases.

## Pipeline

```text
movies_100k.csv
  → remove movie_id and title
  → separate features and box_office_hit
  → 80% training / 20% test split
  → ColumnTransformer
      numeric: median imputation → standard scaling
      genre: most-frequent imputation → one-hot encoding
  → RandomForestClassifier or GradientBoostingClassifier
  → predictions, classification reports, and confusion-matrix plots
```

The split uses `random_state=42`. Both classifiers otherwise use their default constructor settings. The notebook also runs five-fold cross-validation with accuracy as its scoring metric; its current scope and reporting limitations are listed below.

## Run locally

The notebook metadata records **Python 3.12.4**. Its imports require NumPy, pandas, Matplotlib, seaborn, and scikit-learn; JupyterLab provides the notebook interface. Package versions were not recorded in a requirements or lock file, so the commands below provide an inspection and rerun environment rather than an exact reconstruction of the original run.

```bash
git clone https://github.com/namashworks/movie-rating-prediction-ml-pipeline.git
cd movie-rating-prediction-ml-pipeline
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the observed dependencies and launch Jupyter from the repository root:

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn jupyterlab
python -m jupyterlab
```

Open **`Movie_predictor.ipynb`**, select the environment's Python kernel, and use **Restart Kernel and Run All Cells**. Keep `movies_100k.csv` beside the notebook: the data-loading cell uses that relative filename. Training and cross-validation run on all 100,000 records and may take several minutes or longer depending on your machine.

For a recorded rerun, save a separate executed notebook and capture the environment:

```bash
python -m pip freeze > requirements-local.txt
```

No API keys or external services are used by the notebook.

## How to read the saved results

The committed notebook includes historical model outputs and confusion-matrix plots. They have **not been regenerated as part of this documentation update** and should not be treated as fresh validation or guaranteed reproducible scores.

The saved reports illustrate the imbalance problem: both models perform much better on class `0` than class `1`. The stored positive-class recall is 0.46 for Random Forest and 0.51 for Gradient Boosting, so aggregate accuracy alone hides many missed positive cases. These rounded values describe only the saved run on this dataset.

## Known limitations and next experiments

1. **Separate model selection from final evaluation.** Both `cross_val_score` calls currently receive the complete `X, y`, including rows used in the earlier test split. The pipelines keep preprocessing inside each CV fit, but these CV scores are not independent of that test set. For the next experiment, cross-validate only `X_train, y_train` and evaluate the selected configuration once on an untouched test set.
2. **Correct the Gradient Boosting CV summary.** The notebook computes `scores2` and prints its fold scores, then mistakenly prints `scores.mean()` and `scores.std()` from Random Forest. The Gradient Boosting mean and spread must use `scores2` before comparing summaries.
3. **Make reruns reproducible.** Only the split has a fixed seed; neither classifier sets `random_state`, and dependency versions are unpinned. Record versions, estimator settings, seeds, and dataset provenance with new results.
4. **Evaluate the minority class explicitly.** Add a majority-class `DummyClassifier`, a stratified split, balanced accuracy, precision-recall analysis, and a decision threshold tied to the cost of missed hits versus false alarms. The current training/test split does not pass `stratify=y`.
5. **Test new categories and data quality.** `OneHotEncoder` uses its default handling, so a previously unseen genre can raise an error at prediction time. Add explicit handling and input-validation tests before serving predictions.
6. **Establish a real-world target.** Document the source, label definition, feature availability at prediction time, and appropriate validation strategy before making claims about box-office forecasting.

These are documented follow-ups; the notebook code has not been changed by this README update. The repository currently has no automated tests, CI workflow, or committed dependency specification.

## Files

| File | Purpose |
| --- | --- |
| [`Movie_predictor.ipynb`](Movie_predictor.ipynb) | Data inspection, preprocessing, model fitting, evaluation, and plots |
| [`movies_100k.csv`](movies_100k.csv) | Bundled input data; provenance and usage terms are undocumented |

No license file is included in the repository.
