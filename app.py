import streamlit as st
import numpy as np
import pickle

st.title("Customer Churn Prediction App")

# Load model & scaler
model = pickle.load(open("churn_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.subheader("Enter Customer Details")

# User inputs
tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.slider("Monthly Charges", 0, 150, 50)
total_charges = st.slider("Total Charges", 0, 10000, 500)

# ⚠️ Important:
# Number of features must match training data
# Dummy array banate hain
input_data = np.zeros((1, model.n_features_in_))

# Same positions as training
input_data[0][0] = tenure
input_data[0][4] = monthly_charges
input_data[0][5] = total_charges

# Scale input
input_scaled = scaler.transform(input_data)

if st.button("Predict Churn"):
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("⚠️ Customer is likely to churn")
    else:
        st.success("✅ Customer is not likely to churn")
