# Customer Churn Prediction API & Dashboard 🔮

This project is an end-to-end Machine Learning pipeline that predicts customer churn. It demonstrates the ability to train a predictive model (Random Forest) and deploy it via a web-based dashboard for interactive predictions.

This project is highly relevant for roles in **Data Science** and **Machine Learning Engineering**, as customer churn is a classic and highly valuable business problem.

## Features
- **Synthetic Data Generation:** Includes a script to generate realistic customer data.
- **ML Pipeline:** Preprocesses data, handles categorical encoding, scales numerical features, and trains a Random Forest classifier.
- **Interactive Dashboard:** Built with Streamlit, allowing users to input customer profiles and receive real-time churn predictions along with probability scores.

## Tech Stack
- Python
- [Scikit-Learn](https://scikit-learn.org/) (Machine Learning)
- [Pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/) (Data Manipulation)
- [Streamlit](https://streamlit.io/) (Dashboard UI)

## Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/Ankurbarman1/customer-churn-prediction
cd customer-churn-prediction
```

### 2. Create a virtual environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate data and train the model
First, create the synthetic dataset:
```bash
python generate_data.py
```
Next, train the model and generate the saved artifacts (`.joblib` files):
```bash
python train_model.py
```

### 5. Run the application
Start the Streamlit dashboard:
```bash
streamlit run app.py
```

## Author
[Ankur Barman](https://github.com/Ankurbarman1)
