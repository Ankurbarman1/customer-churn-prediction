import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Set page config
st.set_page_config(page_title="Customer Churn Prediction", page_icon="🔮", layout="wide")

@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load('models/churn_model.joblib')
        scaler = joblib.load('models/scaler.joblib')
        encoders = joblib.load('models/label_encoders.joblib')
        return model, scaler, encoders
    except FileNotFoundError:
        return None, None, None

def main():
    st.title("🔮 Customer Churn Prediction Dashboard")
    st.markdown("""
    This dashboard uses a Machine Learning model (Random Forest) to predict whether a customer is likely to churn (leave the service) based on their profile.
    """)
    
    model, scaler, encoders = load_artifacts()
    
    if model is None:
        st.warning("⚠️ Model artifacts not found. Please run `python generate_data.py` followed by `python train_model.py` first.")
        return
        
    st.sidebar.header("Customer Profile Input")
    
    # Input fields
    credit_score = st.sidebar.number_input("Credit Score", min_value=300, max_value=850, value=650)
    geography = st.sidebar.selectbox("Geography", ["France", "Spain", "Germany"])
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    age = st.sidebar.number_input("Age", min_value=18, max_value=100, value=35)
    tenure = st.sidebar.number_input("Tenure (Years)", min_value=0, max_value=20, value=5)
    balance = st.sidebar.number_input("Account Balance ($)", min_value=0.0, value=50000.0, step=1000.0)
    num_of_products = st.sidebar.number_input("Number of Products", min_value=1, max_value=4, value=2)
    has_cr_card = st.sidebar.selectbox("Has Credit Card?", ["Yes", "No"])
    is_active_member = st.sidebar.selectbox("Is Active Member?", ["Yes", "No"])
    estimated_salary = st.sidebar.number_input("Estimated Salary ($)", min_value=0.0, value=60000.0, step=1000.0)
    
    if st.sidebar.button("Predict Churn"):
        # Preprocess inputs
        geo_encoded = encoders['Geography'].transform([geography])[0]
        gender_encoded = encoders['Gender'].transform([gender])[0]
        has_cr_card_val = 1 if has_cr_card == "Yes" else 0
        is_active_val = 1 if is_active_member == "Yes" else 0
        
        input_data = pd.DataFrame({
            'CreditScore': [credit_score],
            'Geography': [geo_encoded],
            'Gender': [gender_encoded],
            'Age': [age],
            'Tenure': [tenure],
            'Balance': [balance],
            'NumOfProducts': [num_of_products],
            'HasCrCard': [has_cr_card_val],
            'IsActiveMember': [is_active_val],
            'EstimatedSalary': [estimated_salary]
        })
        
        # Scale inputs
        input_scaled = scaler.transform(input_data)
        
        # Predict
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0]
        
        st.subheader("Prediction Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.error("🚨 HIGH RISK: Customer is likely to churn!")
            else:
                st.success("✅ LOW RISK: Customer is likely to stay.")
                
        with col2:
            st.metric(label="Probability of Churning", value=f"{prediction_proba[1] * 100:.2f}%")
            
        st.divider()
        st.write("### Model Confidence Breakdown")
        st.progress(float(prediction_proba[1]))

if __name__ == "__main__":
    main()
