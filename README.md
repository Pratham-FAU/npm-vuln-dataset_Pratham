# npm vulnerability prediction

PCOM course project: a training dataset built from public sources following the class
record schema (PCOM-01), a prediction model, and the prediction service for the
competition rounds. **One row = one npm package version at a prediction date.**
The goal column group is the number of new GitHub-reviewed security advisories (GHSAs) for
the package in the 90 days after the prediction date, split by severity.

## Files

| Path | Content |
|---|---|
| `data/training_data.sqlite` | The dataset (table `package_version_record`) |
| `data/training_data.csv` | The same rows as CSV |
| `data/selected_packages.txt` | Package sample used for this version of the data |
| `schema.sql` | `CREATE TABLE` statement (generated from `src/schema.py`) |
| `src/build_dataset.py` | Builds the dataset end to end |
| `src/npm_source.py` | npm registry + download counts |
| `src/github_source.py` | GitHub issue / pull request activity |
| `src/advisories.py` | GitHub-reviewed advisories (via the OSV.dev export) |
| `src/summarize.py` | Prints a summary of the dataset |
| `packages/popular.txt` | Popular packages added to the sample |

## Prediction (Homework 5/6)

**Approach:** two-stage hurdle model with LightGBM.
1. A classifier estimates the probability of at least one new advisory in 90 days.
2. Poisson count models (one per severity, trained on rows with an advisory) estimate how
   many. Severities with fewer than 15 examples use their average instead.

The competition score is the Euclidean distance between predicted and true counts. Most
packages get no advisory, so 0 is the best answer unless the model is confident: the counts
are predicted only when the probability is above 0.6 (chosen on a validation split), and
otherwise all five values are 0. The classifier uses no class weighting, so its
probabilities stay realistic. The result is one row with the five
`target_ghsa_*_count_90d` columns. Features are built only from record-schema columns
(`model/features.py`): log downloads and trends, release activity, GitHub activity,
dependency counts, package age at release and advisory history.

**Evaluation** (`model/metrics.json`): held-out packages from 2026 prediction dates, trained
only on earlier dates. The classifier reaches ROC-AUC 0.78 against 0.55 for the rule
"advisory in the last 12 months" and 0.64 for logistic regression. On the competition
score the model (0.291) is about equal to always predicting 0 (0.289) and better than
probability × count (0.306) or the training mean (0.322).

**Data cutoff:** only data up to June 2026 may be used, so training uses prediction dates
up to 2026-03-01, whose 90-day outcome window ends before June (10,960 of the 13,968
rows). Later rows stay in the dataset file but are not used by `model/train.py`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m model.train                                   # retrain the model
.venv/bin/python predict.py examples/input_express.csv out.csv    # prediction function
.venv/bin/python main.py                                          # web service on :8000
.venv/bin/python tests/fake_competition.py examples/input_express.csv   # end-to-end test
```

If the input CSV has several rows, the most recently published version is used.

**Deployment:** the service runs on an RRZE cloud VM (Ubuntu 24.04, 1 vCPU, 2 GB RAM).
Its 2.4 GB disk is too small for the Docker image, so `deploy/setup_vm.sh` installs the
service in a Python virtual environment as a systemd service (starts on boot, restarts on
failure). Re-running the script updates the VM to the latest code on GitHub. The
`Dockerfile` remains for machines with more disk space.

## How to build the dataset

Requires Python 3.9+ and no extra packages.

```bash
python3 src/build_dataset.py            # 700-package sample, 25 monthly prediction dates
python3 src/summarize.py
```

To also fill the GitHub issue/PR columns, set a GitHub token first (a fine-grained token
with read-only access to public repositories is enough):

```bash
export GITHUB_TOKEN=<your token>
python3 src/build_dataset.py
```

Downloaded data is cached in `cache/` (not committed), so re-runs are fast and an interrupted
run continues where it stopped.

## Data sources

| Columns | Source |
|---|---|
| purl, timestamps, size, file count, dependency counts, stable releases | npm registry (`registry.npmjs.org/<package>`) |
| downloads, observed days | npm downloads API (`api.npmjs.org/downloads/range/...`) |
| issues / pull requests | GitHub REST API (issues list, issue events, search) |
| `ghsa_*`, `target_ghsa_*` | GitHub Advisory Database, GitHub-reviewed records, via the OSV.dev npm export |

## Decisions and assumptions

The schema leaves some points open. These are the choices made here:

- **Prediction dates.** Monthly dates (1st of a month) from 2024-08-01 to the latest
  month whose 90-day outcome window is already over. Each package contributes one row per
  prediction date; a version that is still current at several dates appears once per date
  (unique key: `purl` + `prediction_date`), each time with the features as of that date.
- **Months.** `M0` is the calendar month directly before the prediction date and `M11`
  is eleven months before `M0`. All months are UTC and end-exclusive.
- **Selected version.** The most recently published stable (non-prerelease) version before
  the prediction date. If a package has no stable version, the latest prerelease is used.
- **Package sample.** Stratified with a fixed seed (42): 40% packages with an advisory in
  some outcome window, 30% packages with only older advisories, 30% popular packages
  (`packages/popular.txt`). This keeps enough positive examples. The natural rate of
  advisories is much lower, which matters when evaluating a model.
- **Advisories.** Only `GHSA-*` records marked `github_reviewed`. Withdrawn advisories are
  excluded from the moment they were withdrawn. Severity is the *current* severity, because
  severity history is not published. The schema asks for severity "at prediction" and at the
  "outcome window's end", so this is an approximation.
- **GitHub.** Activity is measured for the repository named in the package's `repository`
  field. Packages from one monorepo share the same values. Months the API data does not fully
  cover (very large repositories exceed the paging limits) are `NULL`, as the schema allows.
  Without a `GITHUB_TOKEN`, all GitHub columns are `NULL`.
- **Downloads.** A month with no observed days has `NULL` downloads and `0` observed days.

## Extension columns

Added after the 224 required columns (allowed by the homework):
`prediction_date`, `package_name`, `github_repo`, `collected_at`.
