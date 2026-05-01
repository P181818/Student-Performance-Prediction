import streamlit as st
import numpy as np
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Student Performance Predictor",
    layout="wide"
)

# ---------------- CUSTOM CLEAN UI ----------------
st.markdown("""
<style>
/* Main container */
.block-container {
    padding-top: 2rem;
}

/* Card style */
.card {
    background-color: #ffffff;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

/* Headings */
h1 {
    text-align: center;
    font-weight: 700;
}

h3 {
    margin-bottom: 10px;
}

/* Button styling */
.stButton>button {
    width: 100%;
    border-radius: 10px;
    height: 3em;
    font-size: 18px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    if not os.path.exists("model.pkl") or not os.path.exists("scaler.pkl"):
        st.error("model.pkl or scaler.pkl not found.")
        st.stop()

    try:
        from joblib import load
        model = load("model.pkl")
        scaler = load("scaler.pkl")
    except:
        import pickle
        try:
            model = pickle.load(open("model.pkl", "rb"))
            scaler = pickle.load(open("scaler.pkl", "rb"))
        except Exception as e:
            st.error(f"Model loading failed: {e}")
            st.stop()

    return model, scaler

model, scaler = load_model()

# ---------------- HEADER ----------------
st.title("🎓 Student Performance Predictor")
st.caption("Predict GPA based on academic, personal, and extracurricular factors")

# ---------------- INPUT CARDS ----------------

col1, col2 = st.columns(2)

# ---- LEFT COLUMN ----
with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("👤 Student Information")
    Age = st.slider("Age", 15, 25, 18)
    Gender = st.selectbox("Gender (0 = Female, 1 = Male)", [0, 1])
    Ethnicity = st.selectbox("Ethnicity", [0, 1, 2])
    ParentalEducation = st.selectbox("ParentalEducation", [0, 1, 2, 3])
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🏠 Support System")
    ParentalSupport = st.selectbox("ParentalSupport", [0, 1, 2, 3])
    st.markdown('</div>', unsafe_allow_html=True)

# ---- RIGHT COLUMN ----
with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📚 Study Habits")
    StudyTimeWeekly = st.slider("StudyTimeWeekly (Hours)", 0.0, 25.0, 10.0)
    Absences = st.slider("Absences", 0, 50, 5)
    Tutoring = st.selectbox("Tutoring (0 = No, 1 = Yes)", [0, 1])
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🎯 Activities")
    Extracurricular = st.selectbox("Extracurricular", [0, 1])
    Sports = st.selectbox("Sports", [0, 1])
    Music = st.selectbox("Music", [0, 1])
    Volunteering = st.selectbox("Volunteering", [0, 1])
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- PREDICTION ----------------
st.markdown("---")
st.subheader("🔮 Prediction")

if st.button("Predict GPA"):

    input_data = np.array([[Age, Gender, Ethnicity, ParentalEducation,
                            StudyTimeWeekly, Absences, Tutoring,
                            ParentalSupport, Extracurricular,
                            Sports, Music, Volunteering]])

    try:
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)

        st.success(f"Predicted GPA: {round(prediction[0], 2)}")

    except Exception as e:
        st.error(f"Prediction failed: {e}")