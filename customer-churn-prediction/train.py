"""Train, tune, evaluate and persist a churn classifier."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score,
                             recall_score, f1_score, classification_report)
from sklearn.model_selection import (train_test_split, StratifiedKFold, RandomizedSearchCV,
                                     cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.features import ChurnFeatureEngineer

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

def normalize_target(series):
    mapping = {"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0}
    values = series.astype(str).str.strip().str.lower().map(mapping)
    if values.isna().any():
        raise ValueError("Churn must contain only Yes/No, 1/0, or True/False.")
    return values.astype(int)

def make_pipeline(model):
    numeric = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
               "average_monthly_spend", "charges_per_tenure_month"]
    categorical = ["gender", "Partner", "Dependents", "PhoneService", "InternetService",
                   "Contract", "PaperlessBilling", "PaymentMethod", "tenure_group"]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])
    return Pipeline([("features", ChurnFeatureEngineer()),
                     ("preprocess", prep), ("classifier", model)])

def best_f2_threshold(y_true, probabilities):
    # Evaluate candidate cutoffs and favor recall (F2) for a retention-oriented workflow.
    candidates = np.linspace(0.10, 0.90, 81)
    best = (0.5, -1.0)
    for threshold in candidates:
        pred = (probabilities >= threshold).astype(int)
        p = precision_score(y_true, pred, zero_division=0)
        r = recall_score(y_true, pred, zero_division=0)
        f2 = 5*p*r/(4*p+r) if (4*p+r) else 0.0
        if f2 > best[1]:
            best = (float(threshold), float(f2))
    return best[0]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "telco_churn_demo.csv"))
    args = parser.parse_args()
    data = pd.read_csv(args.data)
    if "Churn" not in data:
        raise ValueError("Input CSV must contain a 'Churn' target column.")
    y = normalize_target(data.pop("Churn"))
    X = data.drop(columns=["customerID"], errors="ignore")
    if y.nunique() != 2:
        raise ValueError("Churn target must contain both classes.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"classifier__C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}
        ),
        "random_forest": (
            RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1),
            {"classifier__n_estimators": [200, 350, 500],
             "classifier__max_depth": [None, 5, 10, 16],
             "classifier__min_samples_leaf": [1, 2, 4]}
        ),
        "extra_trees": (
            ExtraTreesClassifier(random_state=42, class_weight="balanced", n_jobs=-1),
            {"classifier__n_estimators": [200, 350, 500],
             "classifier__max_depth": [None, 5, 10, 16],
             "classifier__min_samples_leaf": [1, 2, 4]}
        )
    }
    results, fitted = [], {}
    for name, (estimator, params) in candidates.items():
        search = RandomizedSearchCV(
            make_pipeline(estimator), params, n_iter=min(8, np.prod([len(v) for v in params.values()])),
            scoring="roc_auc", cv=cv, n_jobs=-1, random_state=42, refit=True
        )
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        results.append({"model": name, "cv_roc_auc": float(search.best_score_),
                        "best_params": search.best_params_})
        print(f"{name}: CV ROC-AUC={search.best_score_:.4f}; params={search.best_params_}")

    winner = max(results, key=lambda row: row["cv_roc_auc"])["model"]
    best_model = fitted[winner]
    # Out-of-fold probabilities on training data provide a less optimistic threshold estimate.
    oof_prob = cross_val_predict(best_model, X_train, y_train, cv=cv, method="predict_proba",
                                 n_jobs=-1)[:, 1]
    threshold = best_f2_threshold(y_train, oof_prob)
    test_prob = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, test_prob)),
        "pr_auc": float(average_precision_score(y_test, test_prob)),
        "precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "threshold": threshold
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    metadata = {"selected_model": winner, "cv_results": results,
                "test_metrics": metrics, "decision_threshold": threshold,
                "feature_columns": list(X.columns)}
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print("\nSelected:", winner)
    print("Held-out test metrics:", json.dumps(metrics, indent=2))
    print("\nClassification report:\n", classification_report(y_test, test_pred, zero_division=0))
    print(f"Saved model to {MODEL_DIR / 'best_model.joblib'}")

if __name__ == "__main__":
    main()
