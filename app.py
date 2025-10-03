import streamlit as st
import joblib
import pandas as pd

# ------------------- LOAD MODEL -------------------
model = joblib.load("xgb_preterm.pkl")

# ------------------- PAGE CONFIG -------------------
st.set_page_config(
    page_title="Preterm Birth Predictor",
    page_icon="👶",
    layout="centered"
)

# ------------------- CUSTOM STYLING -------------------
st.markdown("""
    <style>
        .main {
            background-color: #f9f9f9;
        }
        .stButton>button {
            background-color: #4CAF50;
            color: white;
            border-radius: 8px;
            padding: 0.6em 1.2em;
            font-size: 16px;
        }
        .stButton>button:hover {
            background-color: #45a049;
        }
        .big-font {
            font-size:22px !important;
            font-weight: bold;
            color: #2E4053;
        }
        .result-card {
            background-color: #ffffff;
            padding: 20px;
            border-radius: 12px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            margin-top: 15px;
        }
    </style>
""", unsafe_allow_html=True)

# ------------------- TITLE -------------------
st.title("👶 Preterm Birth Risk Predictor")
st.markdown("Enter maternal health details below to estimate the **risk of preterm birth**.")

# ------------------- INPUT FORM -------------------
with st.form("prediction_form"):
    st.subheader("📋 Maternal Health Information")

    col1, col2 = st.columns(2)

    with col1:
        maternal_age = st.number_input("Maternal Age (years)", min_value=15, max_value=50, value=25)
        bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=22.0)
        systolic_bp = st.number_input("Systolic Blood Pressure", min_value=80, max_value=200, value=120)
        antenatal_visits = st.number_input("Number of Antenatal Visits", min_value=0, max_value=20, value=5)

    with col2:
        smoking = st.selectbox("Smoking", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        history_preterm = st.selectbox("History of Preterm Birth", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        multiple_pregnancy = st.selectbox("Multiple Pregnancy", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        diabetes = st.selectbox("Diabetes", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        hypertension = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")

    submitted = st.form_submit_button("🔮 Predict")

# ------------------- PREDICTION -------------------
if submitted:
    data = pd.DataFrame([[maternal_age, bmi, systolic_bp, smoking, history_preterm,
                          multiple_pregnancy, diabetes, hypertension, antenatal_visits]],
                        columns=["maternal_age", "bmi", "systolic_bp", "smoking", "history_preterm",
                                 "multiple_pregnancy", "diabetes", "hypertension", "antenatal_visits"])

    prob = model.predict_proba(data)[0][1]
    prediction = "⚠️ High Risk of Preterm Birth" if prob > 0.5 else "✅ Low Risk of Preterm Birth"

    # Show Result in a Card
    st.markdown(f"""
        <div class="result-card">
            <p class="big-font">{prediction}</p>
            <p>Estimated Probability: <b>{prob:.2f}</b></p>
        </div>
    """, unsafe_allow_html=True)

    # ------------------- RECOMMENDATIONS -------------------
    if prob > 0.5:
        st.subheader("🩺 Recommended Steps:")
        st.markdown("""
        - Schedule **more frequent antenatal check-ups** with your doctor.  
        - Maintain a **healthy diet** and ensure adequate hydration.  
        - Avoid **smoking, alcohol, and stress**.  
        - Monitor and manage **blood pressure and blood sugar** if applicable.  
        - Seek **specialist consultation** for high-risk pregnancies.  
        - Rest adequately and avoid heavy physical strain.  
        """)

    else:
        st.info("Continue with regular antenatal visits and healthy lifestyle habits. 🌸")
