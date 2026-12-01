# Customer Churn Prediction Pipeline

An end-to-end supervised ML assignment using Python, pandas, scikit-learn and FastAPI.

## What is included
- `data/telco_churn_demo.csv`: reproducible **synthetic demonstration data** with Telco-style fields. It is not a real customer export. Replace it with an authorized real dataset for a genuine business evaluation.
- Cleaning and feature engineering (`tenure_group`, `average_monthly_spend`, `charges_per_tenure_month`).
- Missing-value imputation, one-hot encoding and numerical scaling in a leakage-safe scikit-learn pipeline.
- Three tuned classifiers: Logistic Regression, Random Forest and HistGradientBoosting.
- Stratified cross-validation, ROC-AUC model selection, precision/recall/F1/PR-AUC evaluation and an F2-based operating threshold.
- Persisted model and threshold, plus a documented FastAPI prediction endpoint.

## Quick start (Python 3.10+)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train.py
uvicorn app:app --reload
```
Open API documentation at http://127.0.0.1:8000/docs.

Training writes `models/best_model.joblib` and `models/metadata.json`. Run training before starting the API.

## Train on a real dataset
Provide a CSV with a target column named `Churn` containing `Yes/No`, `1/0`, or booleans. The project expects the Telco-style feature columns represented in the demo CSV. You can change the path:
```bash
python train.py --data path/to/your_telco_churn.csv
```
Do not include direct identifiers such as `customerID` as predictors. The training script drops that field.

## API
`POST /predict` accepts one customer record in JSON using the raw input columns (excluding `customerID` and `Churn`). Example:
```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 8,
  "PhoneService": "Yes",
  "InternetService": "Fiber optic",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 89.5,
  "TotalCharges": 716.0
}
```
Response:
```json
{
  "churn_probability": 0.73,
  "churn_prediction": 1,
  "decision_threshold": 0.42
}
```
The numbers above are illustrative, not a model result. `1` means predicted churn.

## Evaluation and business considerations
- ROC-AUC measures ranking quality independent of a threshold.
- Precision estimates how many customers flagged as at-risk actually churn; recall estimates how many churners are found.
- The script chooses an F2 threshold on the training split's out-of-fold predictions, emphasizing recall. In a real deployment, choose a threshold using retention-offer cost, customer lifetime value, campaign capacity and the cost of false positives.
- Cross-validation is performed on the training split; a held-out test set is used for final comparison. For production, use temporal validation, monitor drift and calibrate probabilities.
- The synthetic dataset is for demonstrating functionality only. Its metrics must not be presented as evidence of real-world performance.

## Project structure
```text
customer-churn-prediction/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── data/telco_churn_demo.csv
├── src/
│   ├── __init__.py
│   └── features.py
├── models/                 # model artifacts created after training
└── tests/
    └── test_features.py
```

## Assignment submission checklist
1. Install dependencies and run `python train.py`.
2. Review `models/metadata.json` and the printed test metrics.
3. Start the API and test `/health` and `/predict` in `/docs`.
4. Replace synthetic data with a permitted real dataset and retrain.
5. In your report, explain the business threshold and the precision/recall trade-off.
