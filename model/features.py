"""Turn record-schema rows into model features.

Used by both training and prediction, so the model always sees features computed the
same way. Only columns of the class record schema are used (no extension columns),
because the competition input contains just those.
"""

import numpy as np
import pandas as pd

SEVERITIES = ["low", "moderate", "high", "critical", "unknown"]
TARGETS = [f"target_ghsa_{s}_count_90d" for s in SEVERITIES]
MONTHS = range(12)

NPM_SERIES = ["package_downloads", "package_download_days_observed",
              "package_stable_release_count"]
GITHUB_SERIES = ["issues_opened", "issues_closed", "issues_reopened", "pull_requests_opened",
                 "pull_requests_closed_unmerged", "pull_requests_merged",
                 "pull_requests_reopened", "issues_open_at_month_end",
                 "pull_requests_open_at_month_end"]
BASE = ["unpacked_size", "file_count", "dependency_count", "optional_dependency_count",
        "peer_dependency_count", "dev_dependency_count", "bundled_dependency_count"]


def input_columns():
    """Every record-schema column the features are built from."""
    cols = ["package_created_at", "published_at"] + BASE
    for family in NPM_SERIES + GITHUB_SERIES:
        cols += [f"{family}_M{m}" for m in MONTHS]
    cols += [f"ghsa_{s}_count" for s in SEVERITIES]
    for s in SEVERITIES:
        cols += [f"ghsa_{s}_count_M{m}" for m in MONTHS]
    return cols


def _series(df, family):
    return df[[f"{family}_M{m}" for m in MONTHS]].astype(float)


def _window_sum(series, months):
    """Sum over the first `months` months (M0 = most recent); NaN if all values are missing."""
    part = series.iloc[:, :months]
    return part.sum(axis=1, min_count=1)


def _months_since(series):
    """Months since the most recent month with a value > 0 (12 if none in the last year)."""
    values = series.to_numpy()
    out = np.full(len(values), 12.0)
    for m in range(values.shape[1] - 1, -1, -1):
        out[np.nan_to_num(values[:, m]) > 0] = m
    return out


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Feature table (one row per input row). Missing input columns are treated as unknown."""
    df = raw.copy()
    for col in input_columns():
        if col not in df.columns:
            df[col] = np.nan
    for col in input_columns()[2:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    feats = pd.DataFrame(index=df.index)
    created = pd.to_datetime(df["package_created_at"], utc=True, errors="coerce")
    published = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    feats["package_age_at_release_days"] = (published - created).dt.total_seconds() / 86400

    for col in BASE:
        feats[col] = df[col]
    feats["log_unpacked_size"] = np.log1p(df["unpacked_size"])

    downloads = _series(df, "package_downloads")
    for m in range(3):
        feats[f"log_downloads_M{m}"] = np.log1p(downloads.iloc[:, m])
    feats["log_downloads_3m"] = np.log1p(_window_sum(downloads, 3))
    feats["log_downloads_12m"] = np.log1p(_window_sum(downloads, 12))
    feats["downloads_trend"] = (np.log1p(_window_sum(downloads, 3))
                                - np.log1p(downloads.iloc[:, 9:12].sum(axis=1, min_count=1)))
    feats["download_days_observed_12m"] = _window_sum(_series(df, "package_download_days_observed"), 12)

    releases = _series(df, "package_stable_release_count")
    feats["releases_3m"] = _window_sum(releases, 3)
    feats["releases_12m"] = _window_sum(releases, 12)
    feats["months_since_release"] = _months_since(releases)

    for family in GITHUB_SERIES:
        s = _series(df, family)
        if family.endswith("open_at_month_end"):
            feats[f"{family}_M0"] = s.iloc[:, 0]
            feats[f"{family}_change_12m"] = s.iloc[:, 0] - s.iloc[:, 11]
        else:
            feats[f"{family}_3m"] = _window_sum(s, 3)
            feats[f"{family}_12m"] = _window_sum(s, 12)
    feats["has_github_data"] = _series(df, "issues_opened").notna().any(axis=1).astype(int)
    feats["pr_merge_ratio_12m"] = feats["pull_requests_merged_12m"] / (
        feats["pull_requests_merged_12m"] + feats["pull_requests_closed_unmerged_12m"])

    all_months = pd.DataFrame(
        sum(_series(df, f"ghsa_{s}_count").fillna(0).to_numpy() for s in SEVERITIES),
        index=df.index)
    for s in SEVERITIES:
        feats[f"ghsa_{s}_total"] = df[f"ghsa_{s}_count"]
        feats[f"ghsa_{s}_12m"] = _window_sum(_series(df, f"ghsa_{s}_count"), 12)
    feats["ghsa_total"] = df[[f"ghsa_{s}_count" for s in SEVERITIES]].sum(axis=1, min_count=1)
    feats["ghsa_3m"] = all_months.iloc[:, :3].sum(axis=1)
    feats["ghsa_12m"] = all_months.sum(axis=1)
    feats["months_since_ghsa"] = _months_since(all_months)
    return feats.replace([np.inf, -np.inf], np.nan)


class ConstantModel:
    """Fallback count model for severities with too few examples: predicts their average."""

    def __init__(self, value):
        self.value = float(value)

    def predict(self, X):
        return np.full(len(X), self.value)
