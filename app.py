"""
app.py
Main Streamlit application: Login -> Dashboard -> Prediction -> History
Run with:
    streamlit run app.py
"""

import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from database import (
    init_db, create_user, verify_user,
    save_prediction, get_history, get_summary_stats,
    save_symptom_check, get_symptom_history
)
from pdf_report import generate_pdf_report

st.set_page_config(page_title="Stroke Risk Prediction System", page_icon="🧠", layout="centered")
init_db()

# ---------------------------------------------------------------------
# Load model artifacts
# ---------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("stroke_model.pkl")
    scaler = joblib.load("scaler.pkl")
    try:
        encoders = joblib.load("encoders.pkl")
    except FileNotFoundError:
        encoders = None
    return model, scaler, encoders


model, scaler, encoders = load_artifacts()

# Fallback mappings if encoders.pkl wasn't saved (match sklearn LabelEncoder
# alphabetical order on the standard Kaggle stroke dataset). Verify these
# against your own encoders.pkl before trusting them for real predictions.
FALLBACK_MAPS = {
    "gender": {"Female": 0, "Male": 1, "Other": 2},
    "ever_married": {"No": 0, "Yes": 1},
    "work_type": {"Govt_job": 0, "Never_worked": 1, "Private": 2, "Self-employed": 3, "children": 4},
    "Residence_type": {"Rural": 0, "Urban": 1},
    "smoking_status": {"Unknown": 0, "formerly smoked": 1, "never smoked": 2, "smokes": 3},
}


def encode_value(col, label):
    if encoders is not None and col in encoders:
        return int(encoders[col].transform([label])[0])
    return FALLBACK_MAPS[col][label]


# ---------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "page" not in st.session_state:
    st.session_state.page = "dashboard"
if "last_result" not in st.session_state:
    st.session_state.last_result = None


def risk_label_from_prob(prob_pct):
    if prob_pct >= 60:
        return "High Risk"
    elif prob_pct >= 30:
        return "Moderate Risk"
    return "Low Risk"


def risk_badge(label):
    return {"High Risk": "🔴", "Moderate Risk": "🟡", "Low Risk": "🟢"}.get(label, "⚪")


# ---------------------------------------------------------------------
# LOGIN / REGISTER PAGE
# ---------------------------------------------------------------------
def login_page():
    st.title("🏥 Clinical Decision Support System")
    st.subheader("Stroke Risk Prediction — Login")

    tab_login, tab_register = st.tabs(["Login", "Register"])

    with tab_login:
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pass")
        if st.button("Login", use_container_width=True):
            if verify_user(username, password):
                st.session_state.logged_in = True
                st.session_state.username = username
                st.success(f"✅ Login successful — Welcome, {username}")
                st.rerun()
            else:
                st.error("Invalid username or password.")

    with tab_register:
        new_user = st.text_input("Choose a username", key="reg_user")
        new_pass = st.text_input("Choose a password", type="password", key="reg_pass")
        if st.button("Register", use_container_width=True):
            if not new_user or not new_pass:
                st.warning("Please fill in both fields.")
            elif create_user(new_user, new_pass):
                st.success("Account created — you can log in now.")
            else:
                st.error("That username is already taken.")


# ---------------------------------------------------------------------
# DASHBOARD PAGE
# ---------------------------------------------------------------------
def dashboard_page():
    st.title("📊 Patient Dashboard")
    stats = get_summary_stats(st.session_state.username)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Patients Screened", stats["total"])
    col2.metric("High Risk Cases", stats["high_risk"])
    col3.metric("Last Screening", stats["last_screening"][:16] if stats["last_screening"] != "No screenings yet" else "—")

    st.write("")
    c1, c2, c3 = st.columns(3)
    if c1.button("🧠 New Prediction", use_container_width=True):
        st.session_state.page = "predict"
        st.rerun()
    if c2.button("🚨 Symptom Checker", use_container_width=True):
        st.session_state.page = "symptoms"
        st.rerun()
    if c3.button("📋 View History", use_container_width=True):
        st.session_state.page = "history"
        st.rerun()


# ---------------------------------------------------------------------
# PREDICTION PAGE
# ---------------------------------------------------------------------
def predict_page():
    st.title("🧠 Stroke Risk Assessment")

    if st.button("← Back to Dashboard"):
        st.session_state.page = "dashboard"
        st.rerun()

    patient_name = st.text_input("Patient Name")
    gender = st.selectbox("Gender", ["Female", "Male", "Other"])
    age = st.number_input("Age", min_value=1, max_value=110, value=45)
    hypertension = st.selectbox("Hypertension", ["No", "Yes"])
    heart_disease = st.selectbox("Heart Disease", ["No", "Yes"])
    ever_married = st.selectbox("Ever Married", ["No", "Yes"])
    work_type = st.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
    residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])
    avg_glucose_level = st.number_input("Avg Glucose Level (mg/dL)", min_value=40.0, max_value=300.0, value=100.0)

    st.markdown("**BMI Calculator**")
    bc1, bc2 = st.columns(2)
    height_cm = bc1.number_input("Height (cm)", min_value=50.0, max_value=250.0, value=170.0)
    weight_kg = bc2.number_input("Weight (kg)", min_value=10.0, max_value=250.0, value=70.0)
    bmi = weight_kg / ((height_cm / 100) ** 2)
    bmi_status = (
        "Underweight" if bmi < 18.5 else
        "Normal" if bmi < 25 else
        "Overweight" if bmi < 30 else
        "Obese"
    )
    st.info(f"→ BMI: {bmi:.2f} ({bmi_status}) [auto-calculated]")

    smoking_status = st.selectbox("Smoking Status", ["never smoked", "formerly smoked", "smokes", "Unknown"])

    if st.button("Predict Risk", use_container_width=True):
        row = {
            "gender": encode_value("gender", gender),
            "age": age,
            "hypertension": 1 if hypertension == "Yes" else 0,
            "heart_disease": 1 if heart_disease == "Yes" else 0,
            "ever_married": encode_value("ever_married", ever_married),
            "work_type": encode_value("work_type", work_type),
            "Residence_type": encode_value("Residence_type", residence_type),
            "avg_glucose_level": avg_glucose_level,
            "bmi": bmi,
            "smoking_status": encode_value("smoking_status", smoking_status),
        }
        X_new = pd.DataFrame([row])
        prob = model.predict_proba(X_new)[0][1] * 100
        label = risk_label_from_prob(prob)

        result = {
            "patient_name": patient_name or "Unnamed",
            "age": age, "gender": gender, "hypertension": hypertension,
            "heart_disease": heart_disease, "ever_married": ever_married,
            "work_type": work_type, "residence_type": residence_type,
            "avg_glucose_level": avg_glucose_level, "bmi": bmi,
            "smoking_status": smoking_status,
            "risk_probability": prob, "risk_label": label,
        }
        st.session_state.last_result = result
        st.session_state.page = "result"
        st.rerun()


# ---------------------------------------------------------------------
# RESULT PAGE (gauge + save + PDF)
# ---------------------------------------------------------------------
def result_page():
    r = st.session_state.last_result
    if r is None:
        st.warning("No prediction yet.")
        st.session_state.page = "predict"
        st.rerun()
        return

    badge = risk_badge(r["risk_label"])
    st.title(f"{badge} {r['risk_label'].upper()}")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=r["risk_probability"],
        number={"suffix": "%"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "black"},
            "steps": [
                {"range": [0, 30], "color": "#28a745"},
                {"range": [30, 60], "color": "#ffc107"},
                {"range": [60, 100], "color": "#dc3545"},
            ],
        },
        title={"text": "Stroke Probability"}
    ))
    st.plotly_chart(fig, use_container_width=True)

    factors = []
    if r["age"] > 65:
        factors.append("Age above 65")
    if r["hypertension"] == "Yes":
        factors.append("Hypertension present")
    if r["heart_disease"] == "Yes":
        factors.append("Heart disease present")
    if r["avg_glucose_level"] > 140:
        factors.append(f"Elevated glucose ({r['avg_glucose_level']} mg/dL)")
    if r["smoking_status"] in ("formerly smoked", "smokes"):
        factors.append("Smoking history")

    if factors:
        st.markdown("**Risk Factors Identified:**")
        for f in factors:
            st.write(f"• {f}")

    rec = {
        "High Risk": "Refer for further cardiovascular screening.",
        "Moderate Risk": "Recommend routine follow-up and monitoring.",
        "Low Risk": "No immediate concern — maintain healthy habits.",
    }[r["risk_label"]]
    st.markdown(f"**Recommendation:** {rec}")

    c1, c2, c3 = st.columns(3)

    if c1.button("💾 Save to History", use_container_width=True):
        save_prediction({"username": st.session_state.username, **r})
        st.success("Saved to history.")

    if c2.button("📄 Generate PDF Report", use_container_width=True):
        path = generate_pdf_report(r, output_path="stroke_report.pdf")
        with open(path, "rb") as f:
            st.download_button("⬇️ Download PDF", f, file_name="stroke_report.pdf", mime="application/pdf")

    if c3.button("← Back to Dashboard", use_container_width=True):
        st.session_state.page = "dashboard"
        st.rerun()


# ---------------------------------------------------------------------
# BE-FAST SYMPTOM CHECKER PAGE (acute screening, rule-based — not ML)
# ---------------------------------------------------------------------
def symptom_checker_page():
    st.title("🚨 Stroke Symptom Checker (BE-FAST)")
    st.caption("For suspected stroke happening RIGHT NOW — not a long-term risk score.")

    if st.button("← Back to Dashboard"):
        st.session_state.page = "dashboard"
        st.rerun()

    patient_name = st.text_input("Patient Name", key="symptom_patient_name")

    st.markdown("**Check any symptoms currently present:**")
    balance_loss = st.checkbox("🧍 Balance — sudden loss of balance or coordination")
    vision_change = st.checkbox("👁️ Eyes — sudden blurred, double, or lost vision")
    face_drooping = st.checkbox("😐 Face — one side of the face droops or feels numb")
    arm_weakness = st.checkbox("💪 Arm — one arm is weak, numb, or drifts downward")
    speech_difficulty = st.checkbox("🗣️ Speech — slurred speech or trouble speaking/understanding")

    symptoms = {
        "Balance loss": balance_loss,
        "Vision change": vision_change,
        "Face drooping": face_drooping,
        "Arm weakness": arm_weakness,
        "Speech difficulty": speech_difficulty,
    }
    symptom_count = sum(symptoms.values())

    if st.button("Check Symptoms", use_container_width=True):
        if symptom_count > 0:
            result = "EMERGENCY"
            st.error(
                f"🚨 **{symptom_count} stroke symptom(s) detected.** "
                "**Time = Time (T) — call emergency services immediately.** "
                "Note the time symptoms started; this affects treatment options."
            )
            present = [name for name, val in symptoms.items() if val]
            st.markdown("**Symptoms present:** " + ", ".join(present))
        else:
            result = "No acute symptoms"
            st.success(
                "✅ No BE-FAST symptoms currently reported. "
                "This does not rule out stroke risk long-term — use the "
                "Risk Assessment page for that."
            )

        save_symptom_check({
            "username": st.session_state.username,
            "patient_name": patient_name or "Unnamed",
            "face_drooping": face_drooping,
            "arm_weakness": arm_weakness,
            "speech_difficulty": speech_difficulty,
            "balance_loss": balance_loss,
            "vision_change": vision_change,
            "symptom_count": symptom_count,
            "result": result,
        })
        st.info("This check has been logged to history.")


# ---------------------------------------------------------------------
# HISTORY PAGE
# ---------------------------------------------------------------------
def history_page():
    st.title("📋 Prediction History")
    if st.button("← Back to Dashboard"):
        st.session_state.page = "dashboard"
        st.rerun()

    rows = get_history(st.session_state.username)
    if not rows:
        st.info("No predictions saved yet.")
        return

    df = pd.DataFrame(rows, columns=["Patient", "Age", "Gender", "Risk %", "Status", "Date"])
    df["Risk %"] = df["Risk %"].round(1)
    df["Date"] = df["Date"].str[:16]

    def color_status(val):
        color = {"High Risk": "#dc3545", "Moderate Risk": "#ffc107", "Low Risk": "#28a745"}.get(val, "")
        return f"background-color: {color}; color: white" if color else ""

    styler = df.style
    if hasattr(styler, "map"):
        styler = styler.map(color_status, subset=["Status"])
    else:
        styler = styler.applymap(color_status, subset=["Status"])

    st.dataframe(styler, use_container_width=True)


# ---------------------------------------------------------------------
# ROUTER
# ---------------------------------------------------------------------
if not st.session_state.logged_in:
    login_page()
else:
    with st.sidebar:
        st.write(f"👤 Logged in as **{st.session_state.username}**")
        if st.button("Logout"):
            st.session_state.logged_in = False
            st.session_state.page = "dashboard"
            st.rerun()

    page = st.session_state.page
    if page == "dashboard":
        dashboard_page()
    elif page == "symptoms":
        symptom_checker_page()
    elif page == "predict":
        predict_page()
    elif page == "result":
        result_page()
    elif page == "history":
        history_page()
