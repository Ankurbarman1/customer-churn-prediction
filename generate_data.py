import pandas as pd
import numpy as np
import os

def generate_synthetic_data(num_samples=1000):
    np.random.seed(42)
    
    # Generate synthetic features
    customer_id = range(1, num_samples + 1)
    credit_score = np.random.randint(300, 850, size=num_samples)
    geography = np.random.choice(['France', 'Spain', 'Germany'], size=num_samples)
    gender = np.random.choice(['Male', 'Female'], size=num_samples)
    age = np.random.randint(18, 92, size=num_samples)
    tenure = np.random.randint(0, 11, size=num_samples)
    balance = np.random.uniform(0, 250000, size=num_samples)
    num_of_products = np.random.randint(1, 5, size=num_samples)
    has_cr_card = np.random.choice([0, 1], size=num_samples)
    is_active_member = np.random.choice([0, 1], size=num_samples)
    estimated_salary = np.random.uniform(10000, 200000, size=num_samples)
    
    # Simulate a relationship for Churn (Exited)
    # Higher chance to churn if: Age > 45, Balance == 0, Is_Active_Member == 0, Germany
    churn_prob = np.zeros(num_samples)
    
    for i in range(num_samples):
        prob = 0.1 # Base probability
        if age[i] > 45: prob += 0.2
        if balance[i] == 0: prob += 0.1
        if is_active_member[i] == 0: prob += 0.15
        if geography[i] == 'Germany': prob += 0.1
        if num_of_products[i] > 2: prob += 0.3
        
        churn_prob[i] = min(prob, 0.95)
        
    exited = np.random.binomial(1, churn_prob)
    
    df = pd.DataFrame({
        'CustomerID': customer_id,
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_of_products,
        'HasCrCard': has_cr_card,
        'IsActiveMember': is_active_member,
        'EstimatedSalary': estimated_salary,
        'Exited': exited
    })
    
    # Save to CSV
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/churn_data.csv', index=False)
    print("Synthetic dataset generated and saved to data/churn_data.csv")

if __name__ == "__main__":
    generate_synthetic_data()
