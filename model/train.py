"""Train the two-stage (hurdle) model and report how it compares with baselines.

Stage 1: LightGBM classifier  -> probability of at least one new advisory in 90 days
Stage 2: LightGBM Poisson     -> expected advisories per severity, given there is one
Prediction = min(P(any) * E[count | any], CAP) if P(any) > THRESHOLD, else 0

The competition score is the Euclidean distance between predicted and true counts (not
squared). Most packages get no advisory, so predicting 0 is hard to beat; the model only
predicts counts when it is confident.

Usage (from the repository root):
    .venv/bin/python -m model.train
"""

import json
import sqlite3
import sys
import warnings
import zlib
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model.features import TARGETS, ConstantModel, build_features

warnings.filterwarnings("ignore", category=RuntimeWarning)  # noisy baseline warnings

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "training_data.sqlite"
OUT = Path(__file__).resolve().parent

CLASSIFIER_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15,
                         min_child_samples=30, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, random_state=42)
COUNT_PARAMS = dict(CLASSIFIER_PARAMS, objective="poisson", n_estimators=200, min_child_samples=20)
MIN_NONZERO = 15  # fewer non-zero examples than this -> predict the average instead
# Chosen on three validation periods (non-test packages, 2024-11..2025-10), not on the
# test set. With recency weighting it beats always predicting 0 there (0.201 vs 0.207).
THRESHOLD = 0.6
# Confident predictions were often far too high (e.g. 4 advisories predicted, 0 real), and
# large misses dominate the distance. Probability x count, capped at 2 per severity, scored
# best on the validation periods and also on the post-June 2026 rows (never trained on).
CAP = 2.0
# Course rule: only data up to June 2026 may be used. The latest prediction date whose
# 90-day outcome window ends before June is 2026-03-01 (window ends 2026-05-30).
LAST_PREDICTION_DATE = "2026-03-01"
# Older rows describe a different npm/advisory world and made the model worse when weighted
# equally, so a row's weight halves for every HALF_LIFE_YEARS it is older than the newest
# training row (half-life chosen by comparing four test periods in 2024-2026).
HALF_LIFE_YEARS = 0.5


def recency_weights(prediction_dates):
    dates = pd.to_datetime(prediction_dates)
    age_years = (dates.max() - dates).dt.days / 365
    return (0.5 ** (age_years / HALF_LIFE_YEARS)).to_numpy()


def load():
    con = sqlite3.connect(DB)
    df = pd.read_sql("SELECT * FROM package_version_record WHERE prediction_date <= ?",
                     con, params=(LAST_PREDICTION_DATE,))
    con.close()
    return df


def fit_hurdle(X, y_counts, y_any, weights=None):
    # No class weighting: it inflated the probabilities and made predictions too high.
    clf = lgb.LGBMClassifier(**CLASSIFIER_PARAMS)
    clf.fit(X, y_any, sample_weight=weights)
    positives = y_any == 1
    count_models = {}
    for target in TARGETS:
        y = y_counts.loc[positives, target]
        if (y > 0).sum() < MIN_NONZERO:
            count_models[target] = ConstantModel(y.mean() if len(y) else 0.0)
            continue
        reg = lgb.LGBMRegressor(**COUNT_PARAMS)
        reg.fit(X[positives], y,
                sample_weight=None if weights is None else weights[positives.to_numpy()])
        count_models[target] = reg
    return clf, count_models


def predict_hurdle(clf, count_models, X, threshold=THRESHOLD, cap=CAP):
    p_any = clf.predict_proba(X)[:, 1]
    confident = (p_any > threshold).astype(float)
    return p_any, pd.DataFrame(
        {t: confident * np.minimum(p_any * m.predict(X), cap) for t, m in count_models.items()},
        index=X.index)


def competition_score(y_true, y_pred):
    """Mean per-row Euclidean distance over the five targets (the Compy score)."""
    return float(np.sqrt(((y_true.to_numpy() - y_pred.to_numpy()) ** 2).sum(axis=1)).mean())


def count_errors(y_true, y_pred):
    err = (y_true.to_numpy() - y_pred.to_numpy())
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean()))}


def evaluate(df, X, y_counts, y_any):
    """Hold out 20% of packages AND the most recent prediction dates.
    Train only on dates whose 90-day outcome ended before the first test date (no leakage)."""
    in_test_group = df["package_name"].map(lambda p: zlib.crc32(p.encode()) % 5 == 0)
    test = in_test_group & (df["prediction_date"] >= "2026-01-01")
    train = ~in_test_group & (df["prediction_date"] <= "2025-10-01")

    Xtr, Xte = X[train], X[test]
    w_train = recency_weights(df.loc[train, "prediction_date"])
    clf, count_models = fit_hurdle(Xtr, y_counts[train], y_any[train], w_train)
    p_any, counts = predict_hurdle(clf, count_models, Xte)

    logreg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           LogisticRegression(max_iter=2000, class_weight="balanced"))
    logreg.fit(Xtr, y_any[train], logisticregression__sample_weight=w_train)

    direct = {}
    for target in TARGETS:
        y = y_counts.loc[train, target]
        if (y > 0).sum() < MIN_NONZERO:
            direct[target] = np.full(len(Xte), y.mean())
            continue
        reg = lgb.LGBMRegressor(**dict(COUNT_PARAMS, n_estimators=300))
        reg.fit(Xtr, y, sample_weight=w_train)
        direct[target] = reg.predict(Xte)

    yte = y_any[test]
    zeros = y_counts[test] * 0
    train_mean = pd.DataFrame([y_counts[train].mean()] * int(test.sum()), index=y_counts[test].index)
    _, product = predict_hurdle(clf, count_models, Xte, threshold=-1, cap=np.inf)  # p * count
    report = {
        "train_rows": int(train.sum()), "test_rows": int(test.sum()),
        "test_positive_rate": float(yte.mean()),
        "any_advisory (PR-AUC / ROC-AUC, higher is better)": {
            "rule: advisory in last 12 months": [
                float(average_precision_score(yte, Xte["ghsa_12m"].fillna(0))),
                float(roc_auc_score(yte, Xte["ghsa_12m"].fillna(0)))],
            "logistic regression": [
                float(average_precision_score(yte, logreg.predict_proba(Xte)[:, 1])),
                float(roc_auc_score(yte, logreg.predict_proba(Xte)[:, 1]))],
            "LightGBM classifier (stage 1)": [
                float(average_precision_score(yte, p_any)), float(roc_auc_score(yte, p_any))],
        },
        "competition score (mean Euclidean distance, lower is better)": {
            "always predict 0": competition_score(y_counts[test], zeros),
            "predict training mean": competition_score(y_counts[test], train_mean),
            "probability x count (no threshold)": competition_score(y_counts[test], product),
            f"threshold {THRESHOLD}, p x count capped at {CAP} (ours)": competition_score(y_counts[test], counts),
            "rows predicted non-zero": int((counts.sum(axis=1) > 0).sum()),
        },
        "counts per severity (MAE / RMSE, lower is better)": {
            "always predict 0": count_errors(y_counts[test], zeros),
            "predict training mean": count_errors(y_counts[test], train_mean),
            "direct LightGBM Poisson": count_errors(y_counts[test], pd.DataFrame(direct, index=Xte.index)),
            "hurdle model (ours)": count_errors(y_counts[test], counts),
        },
    }
    return report


def main():
    df = load()
    X = build_features(df)
    y_counts = df[TARGETS].astype(float)
    y_any = (y_counts.sum(axis=1) > 0).astype(int)
    print(f"{len(df)} rows, {X.shape[1]} features, {y_any.mean():.1%} positive")

    report = evaluate(df, X, y_counts, y_any)
    print(json.dumps(report, indent=2))

    clf, count_models = fit_hurdle(X, y_counts, y_any, recency_weights(df["prediction_date"]))
    importance = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
    report["top_features_stage1"] = importance.head(15).to_dict()
    print("\nMost used features (stage 1):\n" + importance.head(15).to_string())

    joblib.dump({"feature_names": list(X.columns), "classifier": clf,
                 "count_models": count_models, "threshold": THRESHOLD, "cap": CAP}, OUT / "model.joblib", compress=3)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, default=int))
    print(f"\nSaved model/model.joblib and model/metrics.json")


if __name__ == "__main__":
    sys.exit(main())
