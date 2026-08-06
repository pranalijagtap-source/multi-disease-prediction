"""
AI-Powered Multi-Disease Prediction System
Predicts risk for Diabetes, Heart Disease, Liver Disease, and Kidney Disease
using ML models with SHAP-based explainability.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os
import sys
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from report_generator import generate_health_report

# ---------------------------------------------------------------------------
# PAGE CONFIG + THEME
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Multi-Disease Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

PURPLE = "#7C3AED"
PURPLE_DARK = "#5B21B6"
PURPLE_LIGHT = "#EDE9FE"

st.markdown(f"""
<style>
    .main-header {{
        background: linear-gradient(135deg, {PURPLE_DARK} 0%, {PURPLE} 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
    }}
    .main-header h1 {{ color: white; margin: 0; }}
    .main-header p {{ color: {PURPLE_LIGHT}; margin: 0.3rem 0 0 0; }}
    .risk-card {{
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }}
    .stButton>button {{
        background-color: {PURPLE};
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
    }}
    .stButton>button:hover {{ background-color: {PURPLE_DARK}; }}
    section[data-testid="stSidebar"] {{
        background-color: {PURPLE_LIGHT};
    }}
</style>
""", unsafe_allow_html=True)

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

if "results" not in st.session_state:
    st.session_state.results = {}
if "patient_info" not in st.session_state:
    st.session_state.patient_info = {"name": "", "age": "", "gender": ""}


@st.cache_resource
def load_model(disease_name):
    return joblib.load(os.path.join(MODELS_DIR, f"{disease_name}_model.pkl"))


def predict_and_explain(bundle, input_dict, disease_key):
    feature_names = bundle["feature_names"]
    X = pd.DataFrame([input_dict])[feature_names]

    X_imp = bundle["imputer"].transform(X)
    X_scaled = bundle["scaler"].transform(X_imp)

    proba = bundle["model"].predict_proba(X_scaled)[0][1]
    prediction = bundle["model"].predict(X_scaled)[0]

    shap_values = bundle["explainer"].shap_values(X_scaled)
    if isinstance(shap_values, list):
        sv = shap_values[1][0]
    else:
        sv = shap_values[0][:, 1] if shap_values.ndim == 3 else shap_values[0]

    contributions = dict(zip(feature_names, sv))

    st.session_state.results[disease_key] = {
        "probability": float(proba),
        "prediction": int(prediction),
        "contributions": contributions,
        "input": input_dict,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    return proba, prediction, contributions


def risk_label(proba):
    if proba < 0.3:
        return "Low Risk", "#16A34A", "#DCFCE7"
    elif proba < 0.6:
        return "Moderate Risk", "#D97706", "#FEF3C7"
    else:
        return "High Risk", "#DC2626", "#FEE2E2"


def show_result(disease_name, proba, contributions, top_n=6):
    label, color, bg = risk_label(proba)
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown(f"""
        <div class="risk-card" style="background-color:{bg}; border-left: 6px solid {color};">
            <h3 style="color:{color}; margin:0;">{label}</h3>
            <p style="font-size: 2.2rem; font-weight: 700; margin: 0.3rem 0; color:{color};">{proba*100:.1f}%</p>
            <p style="margin:0; color:#374151;">Predicted probability of {disease_name}</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        sorted_contrib = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:top_n]
        features = [f[0] for f in sorted_contrib][::-1]
        values = [f[1] for f in sorted_contrib][::-1]
        colors = ["#DC2626" if v > 0 else "#16A34A" for v in values]

        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.barh(features, values, color=colors)
        ax.set_xlabel("Impact on prediction (SHAP value)")
        ax.set_title("Why this prediction? (Top contributing factors)", fontsize=10)
        ax.axvline(0, color="#9CA3AF", linewidth=0.8)
        plt.tight_layout()
        st.pyplot(fig)
        st.caption("🔴 Red = increases risk · 🟢 Green = decreases risk")


# ---------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------------------------
st.sidebar.title("🩺 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🏠 Home", "🩸 Diabetes", "❤️ Heart Disease", "🫀 Liver Disease",
     "🧪 Kidney Disease", "📄 Health Report", "📅 Book Appointment"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 👤 Patient Info")
st.session_state.patient_info["name"] = st.sidebar.text_input("Name", st.session_state.patient_info["name"])
st.session_state.patient_info["age"] = st.sidebar.text_input("Age", st.session_state.patient_info["age"])
st.session_state.patient_info["gender"] = st.sidebar.selectbox("Gender", ["", "Male", "Female", "Other"])

st.sidebar.markdown("---")
if st.session_state.results:
    st.sidebar.markdown("### ✅ Tests Completed")
    for k in st.session_state.results:
        st.sidebar.markdown(f"- {k.capitalize()}")

# ---------------------------------------------------------------------------
# HOME
# ---------------------------------------------------------------------------
if page == "🏠 Home":
    st.markdown("""
    <div class="main-header">
        <h1>AI-Powered Multi-Disease Prediction System</h1>
        <p>Explainable ML-based risk screening for Diabetes, Heart, Liver & Kidney Disease</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    This tool uses machine learning models trained on real clinical datasets to estimate your risk
    for four common conditions. Every prediction comes with an explanation of **why** the model
    reached that conclusion, using SHAP (SHapley Additive exPlanations).

    ### How to use
    1. Select a disease from the sidebar
    2. Enter your health parameters
    3. Get an instant risk score with explanation
    4. Repeat for other diseases, then download your combined **Health Report (PDF)**
    5. Optionally book a doctor consultation from the sidebar

    ### ⚠️ Important Disclaimer
    This is a **screening tool built as an academic project**, not a diagnostic device. Predictions
    are based on statistical patterns in training data and should never replace professional medical
    evaluation. Always consult a qualified doctor for actual diagnosis and treatment.
    """)

    col1, col2, col3, col4 = st.columns(4)
    for col, icon, name in zip([col1, col2, col3, col4],
                                 ["🩸", "❤️", "🫀", "🧪"],
                                 ["Diabetes", "Heart Disease", "Liver Disease", "Kidney Disease"]):
        with col:
            st.markdown(f"""
            <div style="text-align:center; padding:1.2rem; background:{PURPLE_LIGHT}; border-radius:10px;">
                <div style="font-size:2.5rem;">{icon}</div>
                <div style="font-weight:600; color:{PURPLE_DARK};">{name}</div>
            </div>
            """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# DIABETES
# ---------------------------------------------------------------------------
elif page == "🩸 Diabetes":
    st.header("🩸 Diabetes Risk Prediction")
    st.caption("Trained on the Pima Indians Diabetes Dataset (768 patient records)")

    with st.form("diabetes_form"):
        c1, c2 = st.columns(2)
        with c1:
            pregnancies = st.number_input("Number of Pregnancies", 0, 20, 1)
            glucose = st.number_input("Glucose Level (mg/dL)", 0, 300, 120)
            bp = st.number_input("Blood Pressure (mm Hg)", 0, 200, 70)
            skin = st.number_input("Skin Thickness (mm)", 0, 100, 20)
        with c2:
            insulin = st.number_input("Insulin Level (mu U/ml)", 0, 900, 80)
            bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
            dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5,
                                   help="A score reflecting family history of diabetes")
            age = st.number_input("Age", 1, 120, 30)
        submitted = st.form_submit_button("🔍 Predict Diabetes Risk")

    if submitted:
        bundle = load_model("diabetes")
        input_dict = {
            "Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": bp,
            "SkinThickness": skin, "Insulin": insulin, "BMI": bmi,
            "DiabetesPedigreeFunction": dpf, "Age": age,
        }
        proba, pred, contrib = predict_and_explain(bundle, input_dict, "diabetes")
        show_result("Diabetes", proba, contrib)

# ---------------------------------------------------------------------------
# HEART DISEASE
# ---------------------------------------------------------------------------
elif page == "❤️ Heart Disease":
    st.header("❤️ Heart Disease Risk Prediction")
    st.caption("Trained on the UCI Cleveland Heart Disease Dataset (303 patient records)")

    with st.form("heart_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", 1, 120, 45)
            sex = st.selectbox("Sex", ["Male", "Female"])
            cp = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina",
                                                    "Non-anginal Pain", "Asymptomatic"])
            trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 0, 250, 120)
        with c2:
            chol = st.number_input("Cholesterol (mg/dl)", 0, 600, 200)
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", ["No", "Yes"])
            restecg = st.selectbox("Resting ECG Result", ["Normal", "ST-T Abnormality", "LV Hypertrophy"])
            thalach = st.number_input("Max Heart Rate Achieved", 0, 250, 150)
        with c3:
            exang = st.selectbox("Exercise Induced Angina?", ["No", "Yes"])
            oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 10.0, 1.0)
            slope = st.selectbox("Slope of Peak Exercise ST", ["Upsloping", "Flat", "Downsloping"])
            ca = st.number_input("Number of Major Vessels (0-3)", 0, 4, 0)
            thal = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversible Defect"])
        submitted = st.form_submit_button("🔍 Predict Heart Disease Risk")

    if submitted:
        bundle = load_model("heart")
        input_dict = {
            "age": age,
            "sex": 1 if sex == "Male" else 0,
            "cp": ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"].index(cp),
            "trestbps": trestbps,
            "chol": chol,
            "fbs": 1 if fbs == "Yes" else 0,
            "restecg": ["Normal", "ST-T Abnormality", "LV Hypertrophy"].index(restecg),
            "thalach": thalach,
            "exang": 1 if exang == "Yes" else 0,
            "oldpeak": oldpeak,
            "slope": ["Upsloping", "Flat", "Downsloping"].index(slope),
            "ca": ca,
            "thal": ["Normal", "Fixed Defect", "Reversible Defect"].index(thal) + 1,
        }
        proba, pred, contrib = predict_and_explain(bundle, input_dict, "heart")
        show_result("Heart Disease", proba, contrib)

# ---------------------------------------------------------------------------
# LIVER DISEASE
# ---------------------------------------------------------------------------
elif page == "🫀 Liver Disease":
    st.header("🫀 Liver Disease Risk Prediction")
    st.caption("Trained on the Indian Liver Patient Dataset (583 patient records)")

    with st.form("liver_form"):
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age", 1, 120, 40)
            gender = st.selectbox("Gender", ["Male", "Female"])
            tb = st.number_input("Total Bilirubin (mg/dL)", 0.0, 80.0, 1.0)
            db = st.number_input("Direct Bilirubin (mg/dL)", 0.0, 40.0, 0.3)
            alkphos = st.number_input("Alkaline Phosphotase (IU/L)", 0, 3000, 200)
        with c2:
            alamine = st.number_input("Alamine Aminotransferase / ALT (IU/L)", 0, 2000, 30)
            aspartate = st.number_input("Aspartate Aminotransferase / AST (IU/L)", 0, 5000, 35)
            tp = st.number_input("Total Proteins (g/dL)", 0.0, 10.0, 6.5)
            albumin = st.number_input("Albumin (g/dL)", 0.0, 6.0, 3.5)
            agr = st.number_input("Albumin/Globulin Ratio", 0.0, 3.0, 1.0)
        submitted = st.form_submit_button("🔍 Predict Liver Disease Risk")

    if submitted:
        bundle = load_model("liver")
        input_dict = {
            "Age": age, "Gender": 1 if gender == "Male" else 0,
            "Total_Bilirubin": tb, "Direct_Bilirubin": db,
            "Alkaline_Phosphotase": alkphos, "Alamine_Aminotransferase": alamine,
            "Aspartate_Aminotransferase": aspartate, "Total_Protiens": tp,
            "Albumin": albumin, "Albumin_and_Globulin_Ratio": agr,
        }
        proba, pred, contrib = predict_and_explain(bundle, input_dict, "liver")
        show_result("Liver Disease", proba, contrib)

# ---------------------------------------------------------------------------
# KIDNEY DISEASE
# ---------------------------------------------------------------------------
elif page == "🧪 Kidney Disease":
    st.header("🧪 Chronic Kidney Disease Risk Prediction")
    st.caption("Trained on the UCI Chronic Kidney Disease Dataset (400 patient records)")
    st.info("ℹ️ Note: this model shows very high test accuracy because the dataset is small "
            "and cleanly separated between classes — a known characteristic of this public dataset, "
            "not a claim of clinical perfection.")

    with st.form("kidney_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", 1, 120, 45)
            bp = st.number_input("Blood Pressure (mm Hg)", 0, 200, 80)
            sg = st.number_input("Specific Gravity (urine)", 1.000, 1.030, 1.020, format="%.3f")
            al = st.number_input("Albumin (0-5)", 0, 5, 0)
            su = st.number_input("Sugar (0-5)", 0, 5, 0)
            rbc = st.selectbox("Red Blood Cells", ["Normal", "Abnormal"])
            pc = st.selectbox("Pus Cell", ["Normal", "Abnormal"])
            pcc = st.selectbox("Pus Cell Clumps", ["Not Present", "Present"])
            ba = st.selectbox("Bacteria", ["Not Present", "Present"])
        with c2:
            bgr = st.number_input("Blood Glucose Random (mg/dl)", 0, 500, 120)
            bu = st.number_input("Blood Urea (mg/dl)", 0, 400, 40)
            sc = st.number_input("Serum Creatinine (mg/dl)", 0.0, 20.0, 1.2)
            sod = st.number_input("Sodium (mEq/L)", 0, 200, 137)
            pot = st.number_input("Potassium (mEq/L)", 0.0, 15.0, 4.5)
            hemo = st.number_input("Hemoglobin (g/dl)", 0.0, 20.0, 13.5)
            pcv = st.number_input("Packed Cell Volume", 0, 60, 40)
        with c3:
            wc = st.number_input("White Blood Cell Count (cells/cumm)", 0, 30000, 8000)
            rc = st.number_input("Red Blood Cell Count (millions/cmm)", 0.0, 8.0, 4.7)
            htn = st.selectbox("Hypertension", ["No", "Yes"])
            dm = st.selectbox("Diabetes Mellitus", ["No", "Yes"])
            cad = st.selectbox("Coronary Artery Disease", ["No", "Yes"])
            appet = st.selectbox("Appetite", ["Good", "Poor"])
            pe = st.selectbox("Pedal Edema", ["No", "Yes"])
            ane = st.selectbox("Anemia", ["No", "Yes"])
        submitted = st.form_submit_button("🔍 Predict Kidney Disease Risk")

    if submitted:
        bundle = load_model("kidney")
        input_dict = {
            "age": age, "bp": bp, "sg": sg, "al": al, "su": su,
            "rbc": 1 if rbc == "Normal" else 0,
            "pc": 1 if pc == "Normal" else 0,
            "pcc": 1 if pcc == "Present" else 0,
            "ba": 1 if ba == "Present" else 0,
            "bgr": bgr, "bu": bu, "sc": sc, "sod": sod, "pot": pot,
            "hemo": hemo, "pcv": pcv, "wc": wc, "rc": rc,
            "htn": 1 if htn == "Yes" else 0,
            "dm": 1 if dm == "Yes" else 0,
            "cad": 1 if cad == "Yes" else 0,
            "appet": 1 if appet == "Good" else 0,
            "pe": 1 if pe == "Yes" else 0,
            "ane": 1 if ane == "Yes" else 0,
        }
        proba, pred, contrib = predict_and_explain(bundle, input_dict, "kidney")
        show_result("Kidney Disease", proba, contrib)

# ---------------------------------------------------------------------------
# HEALTH REPORT
# ---------------------------------------------------------------------------
elif page == "📄 Health Report":
    st.header("📄 Your Combined Health Report")

    if not st.session_state.results:
        st.warning("No predictions yet. Run at least one disease test from the sidebar first.")
    else:
        st.success(f"You've completed {len(st.session_state.results)} test(s): "
                    f"{', '.join(k.capitalize() for k in st.session_state.results)}")

        for disease, res in st.session_state.results.items():
            label, color, bg = risk_label(res["probability"])
            st.markdown(f"""
            <div class="risk-card" style="background-color:{bg}; border-left: 6px solid {color};">
                <b>{disease.capitalize()}</b>: <span style="color:{color}; font-weight:700;">{label}</span>
                ({res['probability']*100:.1f}%) — tested {res['timestamp']}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        if st.button("📥 Generate PDF Health Report"):
            with st.spinner("Generating your report..."):
                pdf_path = generate_health_report(
                    st.session_state.patient_info, st.session_state.results
                )
                with open(pdf_path, "rb") as f:
                    st.download_button(
                        "⬇️ Download Health Report (PDF)",
                        f,
                        file_name=f"health_report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                        mime="application/pdf",
                    )
            st.success("Report generated!")

# ---------------------------------------------------------------------------
# BOOK APPOINTMENT (mock interface)
# ---------------------------------------------------------------------------
elif page == "📅 Book Appointment":
    st.header("📅 Book a Doctor Appointment")
    st.caption("Demo interface — connects your risk results to relevant specialists")

    specialist_map = {
        "diabetes": "Endocrinologist",
        "heart": "Cardiologist",
        "liver": "Hepatologist / Gastroenterologist",
        "kidney": "Nephrologist",
    }

    recommended = []
    for disease, res in st.session_state.results.items():
        if res["probability"] >= 0.5:
            recommended.append((disease, specialist_map[disease], res["probability"]))

    if recommended:
        st.warning("Based on your results, we recommend consulting:")
        for disease, specialist, prob in recommended:
            st.markdown(f"- **{specialist}** (for {disease} risk: {prob*100:.1f}%)")
    else:
        st.info("No elevated-risk results yet, but you can still book a general consultation below.")

    with st.form("appointment_form"):
        c1, c2 = st.columns(2)
        with c1:
            name = st.text_input("Full Name", st.session_state.patient_info.get("name", ""))
            phone = st.text_input("Phone Number")
            specialty = st.selectbox("Specialist", list(set(specialist_map.values())) + ["General Physician"])
        with c2:
            pref_date = st.date_input("Preferred Date", min_value=datetime.now().date(),
                                       value=datetime.now().date() + timedelta(days=1))
            pref_time = st.selectbox("Preferred Time Slot",
                                      ["9:00 AM - 10:00 AM", "10:00 AM - 11:00 AM",
                                       "2:00 PM - 3:00 PM", "4:00 PM - 5:00 PM"])
            mode = st.radio("Consultation Mode", ["In-clinic", "Video Call"])
        notes = st.text_area("Additional Notes (optional)")
        submitted = st.form_submit_button("✅ Confirm Booking")

    if submitted:
        st.balloons()
        st.success(f"""
        **Appointment Requested!**

        - Patient: {name}
        - Specialist: {specialty}
        - Date & Time: {pref_date.strftime('%d %b %Y')}, {pref_time}
        - Mode: {mode}

        *(This is a demo booking interface for the academic project — no real appointment is created.)*
        """)
