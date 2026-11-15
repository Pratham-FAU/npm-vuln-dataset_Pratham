"""Train the two-stage (hurdle) model and report how it compares with baselines.

Stage 1: LightGBM classifier  -> probability of at least one new advisory in 90 days
Stage 2: LightGBM Poisson     -> expected advisories per severity, given there is one
Prediction = P(any) * E[count | any]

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


def load():
    con = sqlite3.connect(DB)
    df = pd.read_sql("SELECT * FROM package_version_record", con)
    con.close()
    return df


def fit_hurdle(X, y_counts, y_any):
    pos_weight = (len(y_any) - y_any.sum()) / max(y_any.sum(), 1)
    clf = lgb.LGBMClassifier(**CLASSIFIER_PARAMS, scale_pos_weight=pos_weight)
    clf.fit(X, y_any)
    positives = y_any == 1
    count_models = {}
    for target in TARGETS:
        y = y_counts.loc[positives, target]
        if (y > 0).sum() < MIN_NONZERO:
            count_models[target] = ConstantModel(y.mean() if len(y) else 0.0)
            continue
        reg = lgb.LGBMRegressor(**COUNT_PARAMS)
        reg.fit(X[positives], y)
        count_models[target] = reg
    return clf, count_models


def predict_hurdle(clf, count_models, X):
    p_any = clf.predict_proba(X)[:, 1]
    return p_any, pd.DataFrame({t: p_any * m.predict(X) for t, m in count_models.items()},
                               index=X.index)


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
    clf, count_models = fit_hurdle(Xtr, y_counts[train], y_any[train])
    p_any, counts = predict_hurdle(clf, count_models, Xte)

    logreg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           LogisticRegression(max_iter=2000, class_weight="balanced"))
    logreg.fit(Xtr, y_any[train])

    direct = {}
    for target in TARGETS:
        y = y_counts.loc[train, target]
        if (y > 0).sum() < MIN_NONZERO:
            direct[target] = np.full(len(Xte), y.mean())
            continue
        reg = lgb.LGBMRegressor(**dict(COUNT_PARAMS, n_estimators=300))
        reg.fit(Xtr, y)
        direct[target] = reg.predict(Xte)

    yte = y_any[test]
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
        "counts per severity (MAE / RMSE, lower is better)": {
            "always predict 0": count_errors(y_counts[test], y_counts[test] * 0),
            "predict training mean": count_errors(
                y_counts[test], pd.DataFrame([y_counts[train].mean()] * int(test.sum()),
                                             index=y_counts[test].index)),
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

    clf, count_models = fit_hurdle(X, y_counts, y_any)  # final model on all data
    importance = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
    report["top_features_stage1"] = importance.head(15).to_dict()
    print("\nMost used features (stage 1):\n" + importance.head(15).to_string())

    joblib.dump({"feature_names": list(X.columns), "classifier": clf,
                 "count_models": count_models}, OUT / "model.joblib", compress=3)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, default=int))
    print(f"\nSaved model/model.joblib and model/metrics.json")


if __name__ == "__main__":
    sys.exit(main())
