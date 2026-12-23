from __future__ import annotations

import logging
import io
import zipfile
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
    Path("loan_approval_model.zip"),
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
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            model_members = [
                name
                for name in archive.namelist()
                if name.lower().endswith((".pkl", ".joblib"))
                and not name.startswith("__MACOSX/")
            ]
            if not model_members:
                raise ValueError(f"No .pkl or .joblib model found inside: {path}")
            model_data = archive.read(model_members[0])
        model = joblib.load(io.BytesIO(model_data))
    else:
        model = joblib.load(path)
    return model


def resolve_model_path() -> Path | None:
    for candidate in DEFAULT_MODEL_PATHS:
        if candidate.is_file():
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


def decision_for_prediction(raw_label: Any, confidence: float | None) -> tuple[str, str]:
    label = str(raw_label)
    if label.lower() in {"1", "class 1", "approved", "approve", "yes", "low risk", "low-risk"}:
        return "Likely Approved", "success"
    if label.lower() in {"0", "class 0", "rejected", "reject", "no", "high risk", "high-risk"}:
        return "Further Review", "warning"
    return f"Model Outcome: {label}", "info"


def risk_tier(confidence: float) -> str:
    if confidence >= 0.80:
        return "High confidence"
    if confidence >= 0.60:
        return "Moderate confidence"
    return "Low confidence"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    profile_image, profile_details = st.columns([0.55, 1.45], gap="small")
    with profile_image:
        st.image(
            "assets/okezie-profile-face.jpg",
            width=58,
            caption=None,
        )
    with profile_details:
        st.markdown(
            """
            <div style="padding-top:7px">
              <div style="font-size:18px;font-weight:800;color:#f8fafc">Okezie</div>
              <div style="font-size:12px;color:#94a3b8">Credit Risk Analyst</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    analyst_name = st.text_input("Analyst name", value="Okezie")

    st.markdown("### Model configuration")
    resolved_path = resolve_model_path()
    model_path_input = st.text_input(
        "Model Artifact Path",
        value=str(resolved_path) if resolved_path else "models/model.pkl",
        help="Path to a joblib/pickle RandomForestClassifier or a ZIP archive containing it.",
    )

    model = None
    model_error: str | None = None
    try:
        model = load_model(model_path_input)
    except Exception as exc:
        model_error = str(exc)
        logger.exception("Failed to load model")

    st.divider()
    st.markdown("### Model metadata")
    if model is not None:
        st.success("System operational")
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
st.markdown(
    """
    <style>
      .stApp {
        background: #F4F7FA;
        color: #172033;
      }
      .block-container {padding-top: 1.8rem; padding-bottom: 2rem; max-width: 1180px;}
      [data-testid="stSidebar"] {
        background: #13233A;
        border-right: 1px solid #223550;
      }
      [data-testid="stSidebar"] * {color: #F8FAFC;}
      [data-testid="stSidebar"] .stTextInput input,
      [data-testid="stSidebar"] .stNumberInput input {
        color: #172033;
        background: #FFFFFF;
      }
      [data-testid="stSidebar"] [data-testid="stImage"] img {
        border-radius:50%; object-fit:cover; border:2px solid #38B2AC;
        aspect-ratio:1 / 1;
      }
      .hero {
        padding:26px 30px;border-radius:12px;color:white;
        background:linear-gradient(112deg,#13233A 0%,#1E3A5F 65%,#0F766E 100%);
        margin-bottom:20px;box-shadow:0 10px 24px rgba(30,58,95,.12);
        border-left:4px solid #38B2AC;
      }
      .hero h1 {margin:0;font-size:34px;line-height:1.15;}
      .hero p {margin:8px 0 0;color:#D9E5F3;font-size:16px;}
      .status-chip {
        display:inline-block;padding:6px 10px;border-radius:999px;
        background:rgba(56,178,172,.18);color:#CCFBF1;font-size:12px;font-weight:700;
        margin-bottom:10px;
      }
      div[data-testid="stMetric"] {
        background:#FFFFFF;border:1px solid #DCE4EC;border-radius:10px;padding:16px;
        box-shadow:0 3px 10px rgba(30,58,95,.04);
      }
      .stTabs [data-baseweb="tab-list"] {
        gap:6px;
        background:#FFFFFF;
        border:1px solid #DCE4EC;
        border-radius:10px;
        padding:5px;
      }
      .stTabs [data-baseweb="tab"] {
        height:42px;
        padding:8px 16px;
        border-radius:7px;
        color:#5A6678;
      }
      .stTabs [aria-selected="true"] {
        background:#E8F3F1;
        color:#0F766E;
        font-weight:700;
      }
      [data-testid="stForm"] {
        background:#FFFFFF;
        border:1px solid #DCE4EC;
        border-radius:10px;
        padding:20px;
        box-shadow:0 3px 10px rgba(30,58,95,.04);
      }
      div[data-testid="stHorizontalBlock"] [data-testid="stMetric"] {
        border-left:3px solid #0F766E;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="hero">
      <div class="status-chip">● LIVE CREDIT DECISION SYSTEM</div>
      <h1>Credit & Loan Risk Intelligence</h1>
      <p>Welcome, {analyst_name}. Analyze one applicant or score a complete portfolio.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

top1, top2, top3 = st.columns(3)
top1.metric("Model", "Random Forest")
top2.metric("Input Features", len(EXPECTED_FEATURES))
top3.metric("Status", "Ready" if model is not None else "Unavailable")

if model is None:
    st.warning(
        "Upload a `.pkl` artifact to `models/model.pkl`, or a ZIP archive containing "
        "the `.pkl` to the repository root, then verify the path in the sidebar."
    )
    st.stop()

tab_single, tab_batch, tab_explain = st.tabs(
    ["Single Applicant", "Batch Portfolio", "Model Insights"]
)

with tab_single:
    st.subheader("Applicant assessment")
    st.caption("Complete the applicant profile, then run the credit risk model.")

    with st.form("applicant_assessment", clear_on_submit=False):
        identity1, identity2 = st.columns([1.4, 1])
        with identity1:
            applicant_name = st.text_input("Applicant name", value="John Doe")
        with identity2:
            application_id = st.text_input("Application ID", value="APP-1001")

        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
            credit_score = st.slider("Credit score", 300, 850, 700, 1)
        with col2:
            annual_income = st.number_input(
                "Annual income", min_value=0.0, max_value=10_000_000.0,
                value=75000.0, step=1000.0, format="%.2f",
            )
            existing_loan_amount = st.number_input(
                "Existing loan amount",
                min_value=0.0,
                max_value=10_000_000.0,
                value=15000.0,
                step=500.0,
                format="%.2f",
            )

        submitted = st.form_submit_button("Run risk assessment", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "Age": age,
            "Annual_Income": annual_income,
            "Credit_Score": credit_score,
            "Existing_Loan_Amount": existing_loan_amount,
        }])
        try:
            scored = run_prediction(model, input_df)
            raw_label = scored.loc[0, "Predicted_Class"]
            confidence = float(scored.loc[0, "Confidence"]) if "Confidence" in scored.columns else None
            decision, level = decision_for_prediction(raw_label, confidence)

            st.divider()
            st.markdown("#### Assessment decision")
            r1, r2, r3 = st.columns(3)
            r1.metric("Applicant", applicant_name)
            r2.metric("Decision", decision)
            r3.metric("Confidence", f"{confidence * 100:.2f}% " if confidence is not None else "N/A")

            if level == "success":
                st.success(f"{applicant_name} — {decision}. Application ID: {application_id}")
            elif level == "warning":
                st.warning(
                    f"{applicant_name} — {decision}. Manual underwriting review is recommended. "
                    f"Application ID: {application_id}"
                )
            else:
                st.info(f"{applicant_name} — {decision}. Application ID: {application_id}")

            debt_ratio = (
                existing_loan_amount / annual_income
                if annual_income > 0
                else float("inf")
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("Credit score", f"{credit_score}")
            c2.metric("Existing debt / income", "N/A" if debt_ratio == float("inf") else f"{debt_ratio:.2%}")
            c3.metric("Confidence tier", risk_tier(confidence) if confidence is not None else "Unavailable")

            with st.expander("View model response details"):
                st.dataframe(scored, use_container_width=True)
        except Exception as exc:
            st.error(f"Inference failed: {exc}")

with tab_batch:
    st.subheader("Batch portfolio scoring")
    st.caption("Upload a CSV containing Age, Annual_Income, Credit_Score, and Existing_Loan_Amount.")

    template_df = pd.DataFrame(columns=EXPECTED_FEATURES)
    st.download_button(
        "Download CSV template",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="loan_application_template.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload applicant CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            scored_batch = run_prediction(model, batch_df)
            scored_batch["Decision"] = [
                decision_for_prediction(label, confidence)[0]
                for label, confidence in zip(
                    scored_batch["Predicted_Class"],
                    scored_batch["Confidence"] if "Confidence" in scored_batch.columns else [None] * len(scored_batch),
                )
            ]

            b1, b2, b3 = st.columns(3)
            b1.metric("Applications", len(scored_batch))
            b2.metric(
                "Likely approved",
                int(scored_batch["Decision"].eq("Likely Approved").sum()),
            )
            b3.metric(
                "Further review",
                int(scored_batch["Decision"].eq("Further Review").sum()),
            )
            st.dataframe(scored_batch, use_container_width=True)
            st.download_button(
                "Download scored portfolio",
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