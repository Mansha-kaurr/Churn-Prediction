# Telco Customer Churn Prediction & Streamlit App

An end-to-end machine learning classification project and interactive **Streamlit** web application that predicts whether a telecom customer is likely to cancel their subscription (`Churn`).

## Dataset
* **Source:** [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
* **File Included:** `WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 customer records covering demographics, subscribed services, contract types, and billing details).

## Model Comparison (Test Set: 1,409 Customers)
Three classification models were trained and evaluated on the cleaned dataset:

| Model | Accuracy | F1-Score (Churn) | Recall (Churn) | Precision (Churn) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (Deployed)** | **82.04%** | **0.637** | 59.5% | 68.5% |
| **XGBoost Classifier** | 81.33% | 0.607 | 54.4% | **68.6%** |
| **Random Forest (`balanced`)** | 77.50% | 0.591 | **61.4%** | 57.0% |

**Why Logistic Regression was chosen:** On this ~7,000-row dataset, Logistic Regression achieved the highest overall accuracy (`82.04%`) and F1-score (`0.637`) while providing well-calibrated probabilities (`predict_proba`) for the Streamlit risk meter.

## Key Steps
* **Data Cleaning:** Converted `TotalCharges` from text to numeric (`pd.to_numeric`), imputed missing values (`SimpleImputer`), and removed duplicate rows.
* **Encoding & Scaling:** Mapped binary columns (`Yes`/`No` → `1`/`0`), consolidated `"No internet service"` flags across add-on services, one-hot encoded multi-category features (`pd.get_dummies`), and scaled numerical values (`StandardScaler`).
* **Interactive Web App (`app.py`):** Loads the saved model and preprocessing artifacts via `joblib` to predict churn risk in real time, alongside exploratory charts of overall churn and contract breakdowns.

## Repository Structure
```text
├── README.md                              # Project overview and model benchmark
├── churn_predictionn.ipynb                # Model training, evaluation, and comparison notebook
├── app.py                                 # Streamlit web application
├── requirements.txt                       # Python dependencies
├── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Dataset (sourced from Kaggle)
├── logistic_model.pkl                     # Trained Logistic Regression model
├── logistic_model_columns.pkl             # Feature column alignment list
├── scaler.pkl                             # Fitted StandardScaler
└── imputer.pkl                            # Fitted SimpleImputer
```

## How to Run Locally
1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/Mansha-kaurr/Churn-Prediction
   cd Churn-Prediction
   pip install -r requirements.txt
   ```
2. **Start the Streamlit app:**
   ```bash
   python -m streamlit run app.py
   ```
