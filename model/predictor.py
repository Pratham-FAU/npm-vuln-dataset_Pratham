"""Load the trained model and predict the five target columns for record-schema input."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from model.features import TARGETS, build_features

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"


class Predictor:
    def __init__(self, path=MODEL_PATH):
        bundle = joblib.load(path)
        self.feature_names = bundle["feature_names"]
        self.classifier = bundle["classifier"]
        self.count_models = bundle["count_models"]
        self.threshold = bundle.get("threshold", 0.0)
        self.cap = bundle.get("cap", np.inf)

    def predict_rows(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Count per severity for every input row.

        The competition scores the distance to the true counts, and most packages get no
        advisory, so 0 is the best answer unless the classifier is confident. Only rows with
        P(any advisory) above the threshold get probability x count, capped per severity
        because large misses dominate the distance."""
        X = build_features(raw)[self.feature_names]
        p_any = self.classifier.predict_proba(X)[:, 1]
        out = pd.DataFrame(index=raw.index)
        for target in TARGETS:
            value = np.minimum(p_any * self.count_models[target].predict(X), self.cap)
            out[target] = np.where(p_any > self.threshold, value, 0.0)
        return out

    def predict(self, raw: pd.DataFrame) -> pd.DataFrame:
        """One-row DataFrame with the five target columns, as the competition requires.

        If the input has several rows (several versions of a package), the most recently
        published version is used, because it describes the package's current state."""
        if raw.empty:
            raise ValueError("input CSV contains no rows")
        row = raw
        if len(raw) > 1 and "published_at" in raw.columns:
            published = pd.to_datetime(raw["published_at"], utc=True, errors="coerce")
            row = raw.loc[[published.fillna(pd.Timestamp.min.tz_localize("UTC")).idxmax()]]
        elif len(raw) > 1:
            row = raw.tail(1)
        pred = self.predict_rows(row.reset_index(drop=True))
        pred = pred.fillna(0.0).clip(lower=0.0).round(4)
        return pred.reset_index(drop=True)
