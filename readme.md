# Credit & Loan Risk Classifier (Streamlit)

Production-oriented Streamlit web application for serving a serialized `scikit-learn` `RandomForestClassifier` (`joblib` numpy pickle) via GitHub and Streamlit Community Cloud.

## Model Summary

- **Estimator:** `RandomForestClassifier` (`n_estimators=100`, `criterion="gini"`, `max_features="sqrt"`)
- **Serialization sklearn version:** `1.6.1`
- **Input features:**
  - `Age`
  - `Annual_Income`
  - `Credit_Score`
  - `Existing_Loan_Amount`

## Local Setup

```bash
git clone <your-repo-url>
cd loan-risk-streamlit
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt