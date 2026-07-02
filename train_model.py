import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import os

def train_and_save_model():
    print("Loading data...")
    if not os.path.exists('data/churn_data.csv'):
        print("Data not found. Please run generate_data.py first.")
        return
        
    df = pd.read_csv('data/churn_data.csv')
    
    # Preprocessing
    # Drop unnecessary columns
    df = df.drop(['CustomerID'], axis=1)
    
    # Encode categorical variables
    label_encoders = {}
    for column in ['Geography', 'Gender']:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le
        
    # Split features and target
    X = df.drop('Exited', axis=1)
    y = df['Exited']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    print("Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save artifacts
    print("Saving model and preprocessors to 'models/' directory...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/churn_model.joblib')
    joblib.dump(scaler, 'models/scaler.joblib')
    joblib.dump(label_encoders, 'models/label_encoders.joblib')
    print("Done!")

if __name__ == "__main__":
    train_and_save_model()
