import joblib
import pandas as pd
import streamlit as st

# ---------------- PAGE ----------------
st.set_page_config(
    page_title="Churn Predictor", page_icon="📊", layout="centered"
)


# ---------------- LOAD MODEL (Cached) ----------------
@st.cache_resource
def load_artifacts():
  model = joblib.load("logistic_model.pkl")
  columns = joblib.load("logistic_model_columns.pkl")
  scaler = joblib.load("scaler.pkl")
  imputer = joblib.load("imputer.pkl")
  return model, columns, scaler, imputer


@st.cache_data
def load_data():
  return pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")


model, columns, scaler, imputer = load_artifacts()

st.title("📊 Customer Churn Predictor")
st.caption("Predict whether a customer is likely to leave.")

st.divider()

# ---------------- INPUTS ----------------
st.subheader("👤 Customer Details")

col1, col2 = st.columns(2)

with col1:
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)

with col2:
    phone = st.selectbox("Phone Service", ["No", "Yes"])
    multiple = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )
    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

st.subheader("📡 Services")

col1, col2 = st.columns(2)

with col1:
    security = st.selectbox(
        "Online Security",
        ["No", "Yes", "No internet service"]
    )
    backup = st.selectbox(
        "Online Backup",
        ["No", "Yes", "No internet service"]
    )
    protection = st.selectbox(
        "Device Protection",
        ["No", "Yes", "No internet service"]
    )

with col2:
    tech = st.selectbox(
        "Tech Support",
        ["No", "Yes", "No internet service"]
    )
    tv = st.selectbox(
        "Streaming TV",
        ["No", "Yes", "No internet service"]
    )
    movies = st.selectbox(
        "Streaming Movies",
        ["No", "Yes", "No internet service"]
    )

st.subheader("💳 Contract & Billing")

col1, col2 = st.columns(2)

with col1:
    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )
    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

with col2:
    paperless = st.selectbox("Paperless Billing", ["No", "Yes"])
    monthly = st.number_input("Monthly Charges", min_value=0.0, value=50.0)
    total = st.number_input("Total Charges", min_value=0.0, value=500.0)

# ---------------- PREDICT ----------------
st.divider()

if st.button("🔮 Predict Churn", use_container_width=True):

    data = {
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }

    input_df = pd.DataFrame([data])

    # Same encoding as training

    bincols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    for col in bincols:
      input_df[col] = input_df[col].map({"Yes": 1, "No": 0})

    # 2. Encode the 5 internet service columns once
    service_cols = [
        "OnlineSecurity",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    for col in service_cols:
      input_df[col] = (
          input_df[col]
          .replace({"No internet service": "No"})
          .map({"Yes": 1, "No": 0})
          .fillna(0)
      )


    input_df = pd.get_dummies(
        input_df,
        columns=[
            "Contract",
            "PaymentMethod",
            "InternetService",
            "MultipleLines",
            "OnlineBackup"
        ],
        dtype=int,
    )

    # Same columns as training
    input_df = input_df.reindex(columns=columns, fill_value=0)

    # Same preprocessing as training
    input_df = imputer.transform(input_df)
    input_df = scaler.transform(input_df)

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.divider()

    if prediction == 1:
        st.error("🚨 HIGH CHURN RISK")
        st.write("This customer is predicted to leave.")
    else:
        st.success("✅ LOW CHURN RISK")
        st.write("This customer is predicted to stay.")

    st.metric("Churn Probability", f"{probability:.1%}")
    st.progress(float(probability))

df = load_data()  # <-- Uses the cached version of WA_Fn-UseC_-Telco-Customer-Churn.csv

st.subheader("📊 Customer Churn Overview")
churn_count = df["Churn"].value_counts()
st.bar_chart(churn_count)

st.subheader("📈 Churn by Contract")
contract_churn = pd.crosstab(df["Contract"], df["Churn"])
st.bar_chart(contract_churn)
