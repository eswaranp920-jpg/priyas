
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Student Grade AI",
    page_icon="🎓",
    layout="wide"
)

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "student_grade_model.pkl"

# ---------------- PREMIUM STYLE ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#f4f7ff,#eef2ff,#f8fafc);
}
.hero {
    padding:30px;
    border-radius:22px;
    background:linear-gradient(120deg,#101d4b,#334fc4);
    color:white;
    margin-bottom:25px;
}
.hero h1 {color:white;}
.hero p {color:#e0e7ff;}
div.stButton>button {
    width:100%;
    border-radius:12px;
    min-height:3rem;
    background:linear-gradient(90deg,#304fc4,#6578ed);
    color:white;
    font-weight:bold;
    border:none;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
<h1>🎓 Student Grade Intelligence</h1>
<p>AI Powered Academic Performance Prediction</p>
</div>
""", unsafe_allow_html=True)

# ---------------- MODEL LOAD ----------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Place student_grade_model.pkl beside app.py"
        )
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error("Model loading failed.")
    st.code(str(e))
    st.info(
        "Your model was saved with scikit-learn 1.6.1. "
        "Install that version in the same Python environment "
        "used to run Streamlit."
    )
    st.stop()

# ---------------- SIDEBAR ----------------
st.sidebar.title("🎓 Student Grade AI")
st.sidebar.info("Enter student academic and personal details.")
st.sidebar.caption("Prediction estimates final grade G3 (0–20).")

# ---------------- INPUT FORM ----------------
with st.form("student_form"):

    st.subheader("👤 Student Profile")

    c1, c2, c3 = st.columns(3)

    with c1:
        school = st.selectbox("School", ["GP", "MS"])
        sex = st.selectbox("Sex", ["F", "M"])
        age = st.slider("Age", 15, 22, 17)
        address = st.selectbox("Address", ["U", "R"])
        famsize = st.selectbox("Family Size", ["GT3", "LE3"])
        Pstatus = st.selectbox("Parents Cohabitation", ["T", "A"])
        Medu = st.selectbox("Mother Education", [0,1,2,3,4])
        Fedu = st.selectbox("Father Education", [0,1,2,3,4])
        Mjob = st.selectbox(
            "Mother Job",
            ["teacher","health","services","at_home","other"]
        )
        Fjob = st.selectbox(
            "Father Job",
            ["teacher","health","services","at_home","other"]
        )

    with c2:
        reason = st.selectbox(
            "School Choice Reason",
            ["home","reputation","course","other"]
        )
        guardian = st.selectbox(
            "Guardian", ["mother","father","other"]
        )
        traveltime = st.selectbox("Travel Time", [1,2,3,4])
        studytime = st.selectbox("Study Time", [1,2,3,4])
        failures = st.selectbox("Past Failures", [0,1,2,3])
        schoolsup = st.selectbox("School Support", ["yes","no"])
        famsup = st.selectbox("Family Support", ["yes","no"])
        paid = st.selectbox("Extra Classes", ["yes","no"])
        activities = st.selectbox("Activities", ["yes","no"])
        nursery = st.selectbox("Attended Nursery", ["yes","no"])
        higher = st.selectbox("Higher Education Goal", ["yes","no"])

    with c3:
        internet = st.selectbox("Internet", ["yes","no"])
        romantic = st.selectbox("Relationship", ["yes","no"])
        famrel = st.slider("Family Relationship", 1, 5, 4)
        freetime = st.slider("Free Time", 1, 5, 3)
        goout = st.slider("Going Out", 1, 5, 3)
        Dalc = st.slider("Weekday Alcohol", 1, 5, 1)
        Walc = st.slider("Weekend Alcohol", 1, 5, 1)
        health = st.slider("Health", 1, 5, 3)
        absences = st.number_input(
            "Absences", min_value=0, max_value=100, value=0
        )
        G1 = st.slider("First Period Grade", 0, 20, 10)
        G2 = st.slider("Second Period Grade", 0, 20, 10)

    submitted = st.form_submit_button("🚀 Predict Student Grade")

# ---------------- PREDICTION ----------------
if submitted:

    input_data = pd.DataFrame([{
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences,
        "G1": G1,
        "G2": G2
    }])

    try:
        prediction = model.predict(input_data)[0]

        st.markdown("---")
        st.subheader("📊 Prediction Result")

        st.metric(
            label="Predicted Final Grade (G3)",
            value=f"{prediction:.2f} / 20"
        )

        if prediction >= 16:
            st.success("Excellent Academic Performance 🌟")
        elif prediction >= 12:
            st.info("Good Academic Performance 👍")
        elif prediction >= 10:
            st.warning("Average Academic Performance")
        else:
            st.error("Needs Academic Improvement")

    except Exception as e:
        st.error("Prediction failed.")
        st.exception(e)
        st.warning(
            "Check whether the input columns match the columns "
            "used during model training."
        )
