import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix, hstack

# ----------------------------- Page setup -----------------------------
st.set_page_config(
    page_title="Fake Job Detection",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "fake_job_model (2).pkl"
VECTORIZER_PATH = BASE_DIR / "fake_job_vectorizer.pkl"
SCALER_PATH = BASE_DIR / "fake_job_scaler.pkl"

NUMERIC_FEATURES = [
    "feat_upfront_payment_terms",
    "feat_personal_financial_data_terms",
    "feat_messaging_app_terms",
    "feat_urgency_pressure_terms",
    "feat_unrealistic_income_terms",
    "feat_free_email_count",
    "feat_email_count",
    "feat_phone_number_count",
    "feat_url_count",
    "has_company_logo",
    "has_questions",
    "feat_company_profile_missing",
    "feat_salary_provided",
    "feat_total_job_text_chars",
]

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1150px;}
      .hero {padding: 1.35rem 1.5rem; border-radius: 16px;
             background: linear-gradient(115deg, #172554, #1e40af); color: white;
             margin-bottom: 1.2rem;}
      .hero h1 {color: white; margin: 0 0 .35rem 0; font-size: 2rem;}
      .hero p {color: #dbeafe; margin: 0;}
      .small-note {color: #64748b; font-size: .88rem;}
      div[data-testid="stMetric"] {border: 1px solid #e2e8f0; padding: 12px;
                                  border-radius: 12px; background: rgba(148,163,184,.06);}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🔎 Fake Job Posting Detection</h1>
      <p>Analyze a job advertisement using the trained Logistic Regression ML model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Load trained artifacts -----------------------------
@st.cache_resource
def load_artifacts():
    missing = [p.name for p in (MODEL_PATH, VECTORIZER_PATH, SCALER_PATH) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing model file(s): " + ", ".join(missing))

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    scaler = joblib.load(SCALER_PATH)

    # These checks catch incompatible or mismatched artifact files early.
    if getattr(scaler, "n_features_in_", None) != len(NUMERIC_FEATURES):
        raise ValueError("The scaler does not match the 14 numeric features expected by this app.")
    expected_features = len(vectorizer.get_feature_names_out()) + len(NUMERIC_FEATURES)
    if getattr(model, "n_features_in_", None) != expected_features:
        raise ValueError(
            "The model, vectorizer and scaler are not from the same training run. "
            "Please upload matching artifact files."
        )
    if not hasattr(model, "predict_proba"):
        raise ValueError("The loaded model does not support probability output.")
    return model, vectorizer, scaler


try:
    model, vectorizer, scaler = load_artifacts()
except Exception as exc:
    st.error("The ML model could not be loaded.")
    st.code(str(exc))
    st.info(
        "Keep app.py, fake_job_model.pkl, fake_job_vectorizer.pkl and "
        "fake_job_scaler.pkl together in the same project folder."
    )
    st.stop()

# ----------------------------- Feature engineering -----------------------------
def extract_numeric_features(
    title, company_profile, description, requirements, benefits,
    has_company_logo, has_questions, salary_provided
):
    combined = " ".join(
        str(value or "").strip()
        for value in (title, company_profile, description, requirements, benefits)
    ).strip()
    lower_text = combined.lower()

    # Keep feature names and order exactly the same as used during model training.
    row = {
        "feat_upfront_payment_terms": int(any(
            phrase in lower_text
            for phrase in ("upfront", "registration fee", "deposit", "pay to apply")
        )),
        "feat_personal_financial_data_terms": int(any(
            phrase in lower_text
            for phrase in ("bank account", "ssn", "credit card", "routing number")
        )),
        "feat_messaging_app_terms": int(any(
            phrase in lower_text
            for phrase in ("whatsapp", "telegram", "hangouts", "signal")
        )),
        "feat_urgency_pressure_terms": int(any(
            phrase in lower_text
            for phrase in ("urgent", "immediate start", "act now", "limited spots")
        )),
        "feat_unrealistic_income_terms": int(any(
            phrase in lower_text
            for phrase in ("easy money", "per day", "weekly payout", "no experience needed")
        )),
        "feat_free_email_count": len(re.findall(
            r"[\w\.-]+@(?:gmail|yahoo|hotmail|outlook)\.com", lower_text
        )),
        "feat_email_count": len(re.findall(
            r"[\w\.-]+@[\w\.-]+\.\w+", lower_text
        )),
        "feat_phone_number_count": len(re.findall(
            r"\+?\d[\d\-\(\) ]{8,}\d", combined
        )),
        "feat_url_count": len(re.findall(r"https?://\S+|www\.\S+", lower_text)),
        "has_company_logo": int(bool(has_company_logo)),
        "has_questions": int(bool(has_questions)),
        "feat_company_profile_missing": int(not str(company_profile or "").strip()),
        "feat_salary_provided": int(bool(salary_provided)),
        "feat_total_job_text_chars": len(combined),
    }
    return combined, pd.DataFrame([row], columns=NUMERIC_FEATURES), row


def predict_job(details):
    combined, numeric_df, raw_features = extract_numeric_features(**details)
    text_matrix = vectorizer.transform([combined])
    numeric_matrix = scaler.transform(numeric_df[NUMERIC_FEATURES].to_numpy())
    full_matrix = hstack([text_matrix, csr_matrix(numeric_matrix)], format="csr")

    prediction = int(model.predict(full_matrix)[0])
    probabilities = model.predict_proba(full_matrix)[0]
    classes = list(model.classes_)
    fake_probability = float(probabilities[classes.index(0)])
    real_probability = float(probabilities[classes.index(1)])
    return prediction, fake_probability, real_probability, raw_features


# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.header("About this project")
    st.write("**Algorithm:** Logistic Regression")
    st.write("**Text processing:** TF-IDF (unigrams + bigrams)")
    st.write("**Additional inputs:** 14 engineered numeric features")
    st.divider()
    st.caption("Model output: 0 = Fake job, 1 = Real job")
    st.caption("The prediction is an automated screening result, not proof of fraud.")

# ----------------------------- Input form -----------------------------
st.subheader("Enter job posting details")
st.write("Fill in the information from the job advertisement. More complete details can improve the usefulness of the screening.")

with st.form("job_details_form", clear_on_submit=False):
    c1, c2 = st.columns(2)
    with c1:
        title = st.text_input("Job title *", placeholder="e.g. Data Entry Operator")
        company_profile = st.text_area(
            "Company profile", height=150,
            placeholder="Company background, website, business details..."
        )
        requirements = st.text_area(
            "Job requirements", height=150,
            placeholder="Skills, education, experience..."
        )
    with c2:
        description = st.text_area(
            "Job description *", height=245,
            placeholder="Paste the complete job description here..."
        )
        benefits = st.text_area(
            "Benefits / perks", height=105,
            placeholder="Salary benefits, insurance, leave, etc..."
        )

    st.markdown("**Additional job details**")
    a, b, c = st.columns(3)
    with a:
        logo_choice = st.radio("Company logo present?", ["Yes", "No"], horizontal=True)
    with b:
        questions_choice = st.radio("Screening questions present?", ["Yes", "No"], horizontal=True)
    with c:
        salary_choice = st.radio("Salary mentioned?", ["Yes", "No"], horizontal=True)

    submitted = st.form_submit_button("🔍 Analyze Job Posting", type="primary", use_container_width=True)

if submitted:
    if not title.strip() or not description.strip():
        st.warning("Please enter at least the Job title and Job description.")
    else:
        details = {
            "title": title,
            "company_profile": company_profile,
            "description": description,
            "requirements": requirements,
            "benefits": benefits,
            "has_company_logo": logo_choice == "Yes",
            "has_questions": questions_choice == "Yes",
            "salary_provided": salary_choice == "Yes",
        }
        try:
            prediction, fake_prob, real_prob, features = predict_job(details)
            st.divider()
            st.subheader("Prediction result")

            if prediction == 0:
                st.error("⚠️ The model classifies this posting as: FAKE JOB")
                shown_confidence = fake_prob
            else:
                st.success("✅ The model classifies this posting as: REAL JOB")
                shown_confidence = real_prob

            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted class", "FAKE" if prediction == 0 else "REAL")
            m2.metric("Fake-job probability", f"{fake_prob * 100:.1f}%")
            m3.metric("Real-job probability", f"{real_prob * 100:.1f}%")
            st.progress(shown_confidence, text=f"Probability of predicted class: {shown_confidence * 100:.1f}%")

            st.subheader("Risk indicators found in the text")
            risk_items = [
                ("Upfront payment / registration fee terms", features["feat_upfront_payment_terms"]),
                ("Requests for personal financial information", features["feat_personal_financial_data_terms"]),
                ("Messaging-app contact terms", features["feat_messaging_app_terms"]),
                ("Urgency / pressure language", features["feat_urgency_pressure_terms"]),
                ("Unrealistic income / easy-money language", features["feat_unrealistic_income_terms"]),
                ("Free email address found", features["feat_free_email_count"] > 0),
                ("Phone number found", features["feat_phone_number_count"] > 0),
                ("External link found", features["feat_url_count"] > 0),
                ("Company profile missing", features["feat_company_profile_missing"]),
            ]
            left, right = st.columns(2)
            for index, (label, found) in enumerate(risk_items):
                target = left if index % 2 == 0 else right
                target.write(("🔴 " if found else "🟢 ") + label + (": Found" if found else ": Not detected"))

            with st.expander("View all 14 numeric features used by the model"):
                feature_table = pd.DataFrame(
                    [{"Feature": key, "Value": value} for key, value in features.items()]
                )
                st.dataframe(feature_table, use_container_width=True, hide_index=True)

            st.info(
                "Important: A real employer can use a free email address or messaging app, "
                "and a fake posting may avoid obvious warning words. Verify the company website, "
                "official contact details and never pay money to obtain a job. "
                "The model's probability is not a guarantee."
            )
        except Exception as exc:
            st.error("Prediction failed. Check that all three model files belong to the same trained model.")
            st.code(str(exc))

st.divider()
st.markdown(
    '<p class="small-note">Fake Job Posting Detection · Machine Learning project · Logistic Regression + TF-IDF</p>',
    unsafe_allow_html=True,
)
