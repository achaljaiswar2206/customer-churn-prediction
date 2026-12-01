import pandas as pd
from src.features import ChurnFeatureEngineer

def test_feature_engineering_adds_three_features():
    sample = pd.DataFrame({
        "tenure": [0, 12], "MonthlyCharges": [50.0, 60.0],
        "TotalCharges": [None, 720.0]
    })
    result = ChurnFeatureEngineer().fit_transform(sample)
    assert {"tenure_group", "average_monthly_spend", "charges_per_tenure_month"} <= set(result.columns)
    assert result.loc[0, "average_monthly_spend"] == 50.0
    assert result.loc[1, "tenure_group"] == "7-12"
