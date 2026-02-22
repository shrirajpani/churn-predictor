# app.py
#i am updating 2nd time
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# --- Load model and preprocessor ---
model_path = os.path.join("model", "rf_model.pkl")
preprocessor_path = os.path.join("model", "preprocessor.pkl")

model = joblib.load(model_path)
preprocessor = joblib.load(preprocessor_path)

# --- UI config ---
st.set_page_config(page_title="Customer Churn Predictor", layout="wide")
st.title("Customer Churn Prediction App")
st.markdown("Upload customer data or use the form below to predict churn risk.")

st.sidebar.header("How to Use")
st.sidebar.markdown("""
- Fill out the form below to predict churn for a single customer.
- Or upload a CSV file with multiple customer records (same structure).
""")

# --- Single Customer Input ---
st.header("Predict for a Single Customer")

def user_input_form():
    gender = st.selectbox("Gender", ["Male", "Female"])
    SeniorCitizen = st.selectbox("SeniorCitizen", [0, 1])
    Partner = st.selectbox("Partner", ["Yes", "No"])
    Dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    PhoneService = st.selectbox("PhoneService", ["Yes", "No"])
    MultipleLines = st.selectbox("MultipleLines", ["Yes", "No", "No phone service"])
    InternetService = st.selectbox("InternetService", ["DSL", "Fiber optic", "No"])
    OnlineSecurity = st.selectbox("OnlineSecurity", ["Yes", "No", "No internet service"])
    OnlineBackup = st.selectbox("OnlineBackup", ["Yes", "No", "No internet service"])
    DeviceProtection = st.selectbox("DeviceProtection", ["Yes", "No", "No internet service"])
    TechSupport = st.selectbox("TechSupport", ["Yes", "No", "No internet service"])
    StreamingTV = st.selectbox("StreamingTV", ["Yes", "No", "No internet service"])
    StreamingMovies = st.selectbox("StreamingMovies", ["Yes", "No", "No internet service"])
    Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    PaperlessBilling = st.selectbox("PaperlessBilling", ["Yes", "No"])
    PaymentMethod = st.selectbox("PaymentMethod", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    MonthlyCharges = st.number_input("MonthlyCharges", value=50.0)
    TotalCharges = st.number_input("TotalCharges", value=100.0)

    input_dict = {
        'gender': gender,
        'SeniorCitizen': SeniorCitizen,
        'Partner': Partner,
        'Dependents': Dependents,
        'tenure': tenure,
        'PhoneService': PhoneService,
        'MultipleLines': MultipleLines,
        'InternetService': InternetService,
        'OnlineSecurity': OnlineSecurity,
        'OnlineBackup': OnlineBackup,
        'DeviceProtection': DeviceProtection,
        'TechSupport': TechSupport,
        'StreamingTV': StreamingTV,
        'StreamingMovies': StreamingMovies,
        'Contract': Contract,
        'PaperlessBilling': PaperlessBilling,
        'PaymentMethod': PaymentMethod,
        'MonthlyCharges': MonthlyCharges,
        'TotalCharges': TotalCharges
    }

    return pd.DataFrame([input_dict])

input_df = user_input_form()

if st.button("Predict Churn (Single Customer)"):
    try:
        transformed = preprocessor.transform(input_df)
        prediction = model.predict(transformed)[0]
        probability = model.predict_proba(transformed)[0][1]

        st.success(f"Prediction: {'Churn' if prediction == 1 else 'No Churn'}")
        st.info(f"Churn Probability: {probability:.2%}")
    except Exception as e:
        st.error(" Error during prediction.")
        st.exception(e)

# --- Batch Prediction ---
st.header("📂 Predict from CSV File (Batch)")

uploaded_file = st.file_uploader("Upload a CSV file with customer records", type=["csv"])

if uploaded_file:
    try:
        batch_data = pd.read_csv(uploaded_file)

        # 🔧 Handle blank spaces and missing values
        batch_data.replace(" ", np.nan, inplace=True)
        batch_data.dropna(inplace=True)

        # Transform and predict
        transformed_batch = preprocessor.transform(batch_data)
        batch_preds = model.predict(transformed_batch)
        batch_probs = model.predict_proba(transformed_batch)[:, 1]

        output_df = batch_data.copy()
        output_df["Churn Prediction"] = batch_preds
        output_df["Churn Probability"] = batch_probs

        st.success(" Batch predictions completed.")
        st.dataframe(output_df.head(10))

        csv = output_df.to_csv(index=False).encode()
        st.download_button("📥 Download Results CSV", csv, "churn_predictions.csv", "text/csv")

    except Exception as e:
        st.error(" Error: Please upload a valid CSV with the expected columns.")
        st.exception(e)
