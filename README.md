# Credit Risk Assessment AI Agent

This Streamlit application is an AI-powered tool designed to assist financial institutions in evaluating loan applicants. It analyzes key financial and behavioral data to generate risk classifications that support lending decisions.

## Features

- **Interactive UI**: User-friendly interface for inputting applicant data
- **AI-Powered Assessment**: Machine learning model trained on synthetic financial data
- **Risk Classification**: Categorizes applicants as Low, Medium, or High risk
- **Visual Insights**: Displays risk probabilities and model feature importance
- **Real-time Analysis**: Instant risk assessment based on provided data

## Installation

1. Clone or download this repository
2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Run the Streamlit app:
   ```
   streamlit run app.py
   ```

2. Open your web browser and navigate to the provided local URL (usually http://localhost:8501)

3. Enter the applicant's information in the sidebar:
   - Age
   - Annual Income
   - Credit Score
   - Loan Amount
   - Years of Employment
   - Debt-to-Income Ratio

4. Click "Assess Risk" to get the risk classification and recommendations

## Model Details

The AI agent uses a Random Forest classifier trained on synthetic financial data. The model considers the following features:

- Age
- Annual Income
- Credit Score
- Loan Amount
- Years of Employment
- Debt-to-Income Ratio

Risk levels are classified as:
- **Low Risk**: Suitable for standard loan approval
- **Medium Risk**: May require additional verification or adjusted terms
- **High Risk**: High likelihood of default; consider declining or requiring guarantees

## Disclaimer

This is a demonstration tool for educational purposes. In a real-world scenario:
- Use actual historical loan data for model training
- Implement proper data validation and security measures
- Consult with financial experts and regulatory compliance officers
- Consider additional factors not included in this model
- Regularly update and retrain the model with new data

## Technologies Used

- Streamlit
- scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn