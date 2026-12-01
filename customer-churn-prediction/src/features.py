"""Leakage-safe, reusable feature engineering for Telco-style churn data."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds tenure and spend features while preserving raw columns."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        tenure = pd.to_numeric(frame.get("tenure", 0), errors="coerce")
        monthly = pd.to_numeric(frame.get("MonthlyCharges", np.nan), errors="coerce")
        total = pd.to_numeric(frame.get("TotalCharges", np.nan), errors="coerce")

        frame["tenure_group"] = pd.cut(
            tenure, bins=[-1, 6, 12, 24, 48, np.inf],
            labels=["0-6", "7-12", "13-24", "25-48", "49+"]
        ).astype("object")
        frame["average_monthly_spend"] = total / tenure.replace(0, np.nan)
        frame["charges_per_tenure_month"] = total / tenure.replace(0, np.nan)
        # For new/zero-tenure customers, use the current monthly charge as a sensible proxy.
        frame["average_monthly_spend"] = frame["average_monthly_spend"].fillna(monthly)
        frame["charges_per_tenure_month"] = frame["charges_per_tenure_month"].fillna(monthly)
        return frame
