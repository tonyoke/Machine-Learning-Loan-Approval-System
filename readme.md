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

## Model Artifact

The app automatically loads `loan_approval_model.zip` from the repository root.
It also supports a plain `models/model.pkl` or `model.pkl`, and can load a ZIP
that contains a `.pkl` or `.joblib` model file.

## Interactive Interface

The Streamlit dashboard provides:

- Personalized analyst and applicant details
- Guided single-applicant risk assessment
- Batch CSV portfolio scoring with downloadable results
- Model metadata, feature importance, and confidence information
- Responsive, enterprise-style navigation and result indicators

## Local Setup

```bash
git clone <your-repo-url>
cd loan-risk-streamlit
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt