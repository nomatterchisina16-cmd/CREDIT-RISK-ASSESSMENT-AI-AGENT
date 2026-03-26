import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config
st.set_page_config(page_title="Credit Risk Assessment AI Agent", page_icon="💰", layout="wide")

# Title
st.title("💰 Credit Risk Assessment AI Agent")
st.markdown("This AI agent helps financial institutions evaluate loan applicants by analyzing key financial and behavioral data.")

# Sidebar for inputs
st.sidebar.header("Applicant Information")

age = st.sidebar.slider("Age", 18, 80, 30)
income = st.sidebar.number_input("Annual Income ($)", min_value=0, value=50000)
credit_score = st.sidebar.slider("Credit Score", 300, 850, 650)
loan_amount = st.sidebar.number_input("Loan Amount ($)", min_value=0, value=100000)
employment_years = st.sidebar.slider("Years of Employment", 0, 50, 5)
debt_to_income = st.sidebar.slider("Debt-to-Income Ratio (%)", 0.0, 100.0, 30.0)

# Function to generate synthetic data and train model
@st.cache_data
def train_model():
    np.random.seed(42)
    n_samples = 10000

    # Generate synthetic data
    data = {
        'age': np.random.randint(18, 80, n_samples),
        'income': np.random.randint(20000, 200000, n_samples),
        'credit_score': np.random.randint(300, 850, n_samples),
        'loan_amount': np.random.randint(5000, 500000, n_samples),
        'employment_years': np.random.randint(0, 40, n_samples),
        'debt_to_income': np.random.uniform(0, 100, n_samples)
    }

    df = pd.DataFrame(data)

    # Create risk labels based on rules
    def calculate_risk(row):
        score = 0
        if row['credit_score'] < 600: score += 2
        elif row['credit_score'] < 700: score += 1

        if row['debt_to_income'] > 40: score += 2
        elif row['debt_to_income'] > 30: score += 1

        if row['income'] < 40000: score += 1

        if row['loan_amount'] / row['income'] > 0.5: score += 1

        if row['employment_years'] < 2: score += 1

        if row['age'] < 25: score += 1

        if score <= 2: return 0  # Low risk
        elif score <= 4: return 1  # Medium risk
        else: return 2  # High risk

    df['risk_level'] = df.apply(calculate_risk, axis=1)

    # Prepare features and target
    X = df[['age', 'income', 'credit_score', 'loan_amount', 'employment_years', 'debt_to_income']]
    y = df['risk_level']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Test accuracy
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    return model, accuracy, df

# Train model
model, accuracy, df = train_model()

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.header("Risk Assessment")

    if st.button("Assess Risk", type="primary"):
        # Prepare input data
        input_data = pd.DataFrame({
            'age': [age],
            'income': [income],
            'credit_score': [credit_score],
            'loan_amount': [loan_amount],
            'employment_years': [employment_years],
            'debt_to_income': [debt_to_income]
        })

        # Make prediction
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        # Display results
        risk_levels = ['Low Risk', 'Medium Risk', 'High Risk']
        risk_colors = ['🟢', '🟡', '🔴']

        st.success(f"**Risk Classification: {risk_colors[prediction]} {risk_levels[prediction]}**")

        st.subheader("Risk Probabilities")
        prob_df = pd.DataFrame({
            'Risk Level': risk_levels,
            'Probability': probabilities
        })
        st.bar_chart(prob_df.set_index('Risk Level'))

        # Recommendations
        st.subheader("Recommendations")
        if prediction == 0:
            st.write("✅ This applicant appears to be a low-risk borrower. Consider approving the loan.")
        elif prediction == 1:
            st.write("⚠️ This applicant has moderate risk. Consider additional verification or adjusted terms.")
        else:
            st.write("❌ This applicant is high-risk. Consider declining the loan or requiring additional guarantees.")

with col2:
    st.header("Model Insights")

    st.metric("Model Accuracy", f"{accuracy:.2%}")

    st.subheader("Feature Importance")
    feature_importance = pd.DataFrame({
        'Feature': ['Age', 'Income', 'Credit Score', 'Loan Amount', 'Employment Years', 'Debt-to-Income'],
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)

    st.bar_chart(feature_importance.set_index('Feature'))

    st.subheader("Data Distribution")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x='risk_level', ax=ax)
    ax.set_xticklabels(['Low', 'Medium', 'High'])
    ax.set_xlabel('Risk Level')
    ax.set_ylabel('Count')
    ax.set_title('Risk Level Distribution')
    st.pyplot(fig)

# Footer
st.markdown("---")
st.markdown("**Disclaimer:** This is a demonstration AI agent. Always consult with financial experts and use additional verification methods for real lending decisions.")