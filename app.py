from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration & Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EXPECTED_FEATURES: list[str] = [
    "Age",
    "Annual_Income",
    "Credit_Score",
    "Existing_Loan_Amount",
]

DEFAULT_MODEL_PATHS: list[Path] = [
    Path("models/model.pkl"),
    Path("model.pkl"),
]

st.set_page_config(
    page_title="Credit & Loan Risk Classifier",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained Random Forest model...")
def load_model(model_path: str) -> Any:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at: {path.resolve()}")
    model = joblib.load(path)
    return model


def resolve_model_path() -> Path | None:
    for candidate in DEFAULT_MODEL_PATHS:
        if candidate.exists():
            return candidate
    return None


def validate_features(model: Any) -> list[str]:
    if hasattr(model, "feature_names_in_"):
        return [str(col) for col in model.feature_names_in_]
    return EXPECTED_FEATURES


def format_class_label(raw_label: Any) -> str:
    if isinstance(raw_label, (int, np.integer)):
        return f"Class {int(raw_label)}"
    return str(raw_label)


def run_prediction(model: Any, df: pd.DataFrame) -> pd.DataFrame:
    feature_cols = validate_features(model)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    X = df[feature_cols].copy()
    preds = model.predict(X)

    result = df.copy()
    result["Predicted_Class"] = [format_class_label(p) for p in preds]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = getattr(model, "classes_", range(proba.shape[1]))
        for idx, cls in enumerate(classes):
            result[f"Prob_{format_class_label(cls)}"] = np.round(proba[:, idx], 4)
        result["Confidence"] = np.round(np.max(proba, axis=1), 4)

    return result


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Model Settings")
    resolved_path = resolve_model_path()
    model_path_input = st.text_input(
        "Model Artifact Path",
        value=str(resolved_path) if resolved_path else "models/model.pkl",
        help="Path to the joblib/pickle RandomForestClassifier file in the repo.",
    )

    model = None
    model_error: str | None = None
    try:
        model = load_model(model_path_input)
    except Exception as exc:
        model_error = str(exc)
        logger.exception("Failed to load model")

    st.divider()
    st.subheader("Model Metadata")
    if model is not None:
        st.caption(f"Estimator: `{type(model).__name__}`")
        st.caption(f"Trees (`n_estimators`): `{getattr(model, 'n_estimators', 'N/A')}`")
        st.caption(f"Features (`n_features_in_`): `{getattr(model, 'n_features_in_', 'N/A')}`")
        sklearn_ver = getattr(model, "_sklearn_version", "unknown")
        st.caption(f"Trained sklearn: `{sklearn_ver}`")
    else:
        st.error("Model not loaded")
        if model_error:
            st.caption(model_error)


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.title("📊 Credit & Loan Risk Classifier")
st.write(
    "Industry-ready Streamlit inference app backed by a serialized "
    "`RandomForestClassifier` trained on demographic and credit features."
)

if model is None:
    st.warning(
        "Upload your `.pkl` artifact to `models/model.pkl` in your GitHub repository "
        "or verify the path in the sidebar."
    )
    st.stop()

tab_single, tab_batch, tab_explain = st.tabs(
    ["Single Applicant", "Batch CSV Scoring", "Model Diagnostics"]
)

with tab_single:
    st.subheader("Single Applicant Assessment")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
        credit_score = st.number_input(
            "Credit Score", min_value=300, max_value=850, value=700, step=1
        )
    with col2:
        annual_income = st.number_input(
            "Annual Income", min_value=0.0, max_value=10_000_000.0, value=75000.0, step=1000.0
        )
        existing_loan_amount = st.number_input(
            "Existing Loan Amount",
            min_value=0.0,
            max_value=10_000_000.0,
            value=15000.0,
            step=500.0,
        )

    if st.button("Predict Risk", type="primary"):
        input_df = pd.DataFrame(
            [
                {
                    "Age": age,
                    "Annual_Income": annual_income,
                    "Credit_Score": credit_score,
                    "Existing_Loan_Amount": existing_loan_amount,
                }
            ]
        )
        try:
            scored = run_prediction(model, input_df)
            pred_label = scored.loc[0, "Predicted_Class"]
            confidence = scored.loc[0, "Confidence"] if "Confidence" in scored.columns else None

            m1, m2 = st.columns(2)
            m1.metric("Predicted Outcome", pred_label)
            if confidence is not None:
                m2.metric("Confidence", f"{confidence * 100:.2f}%")

            st.dataframe(scored, use_container_width=True)
        except Exception as exc:
            st.error(f"Inference failed: {exc}")

with tab_batch:
    st.subheader("Batch CSV Scoring")
    template_df = pd.DataFrame(columns=EXPECTED_FEATURES)
    st.download_button(
        "Download CSV Template",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="input_template.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            scored_batch = run_prediction(model, batch_df)
            st.dataframe(scored_batch, use_container_width=True)
            st.download_button(
                "Download Scored Results",
                data=scored_batch.to_csv(index=False).encode("utf-8"),
                file_name="scored_predictions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Batch scoring failed: {exc}")

with tab_explain:
    st.subheader("Feature Importances")
    if hasattr(model, "feature_importances_"):
        feature_cols = validate_features(model)
        imp_df = pd.DataFrame(
            {
                "Feature": feature_cols,
                "Importance": model.feature_importances_,
            }
        ).sort_values("Importance", ascending=False)
        st.bar_chart(imp_df.set_index("Feature"))
        st.dataframe(imp_df, use_container_width=True)
    else:
        st.info("This estimator does not expose `feature_importances_`.")