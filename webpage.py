import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import base64

import streamlit as st
from fpdf import FPDF

from features import CATEGORICAL_FEATURES, YES_NO, age_to_category, calculate_bmi
from predict import predict

AVERAGE_RISK = 8.6  # % of people in the dataset who reported heart disease
DISCLAIMER = (
    "This is a student project, not a medical diagnosis. "
    "If you have chest pain or trouble breathing, get emergency help."
)


def build_report(input_data, results, consult, explanation):
    """Build the PDF in memory, so no one's health data is written to the server."""
    pdf = FPDF()
    pdf.add_page()

    def line(text, height=7, **kwargs):
        pdf.multi_cell(0, height, text=text, new_x="LMARGIN", new_y="NEXT", **kwargs)

    pdf.set_font("Helvetica", style="B", size=16)
    line("Heart Disease Risk Report", height=12, align="C")
    pdf.set_font("Helvetica", size=11)
    ensemble = results["Ensemble"]
    line(f"Prediction: {ensemble['label']} ({ensemble['probability']}%)")
    line(consult)
    line(explanation)
    pdf.ln(4)
    line("Your answers:")
    for key, value in input_data.items():
        line(f"- {key}: {value}")
    pdf.ln(4)
    line("What each model estimated:")
    for name, result in results.items():
        line(f"- {name}: {result['probability']}%")
    pdf.ln(4)
    line(DISCLAIMER)
    return bytes(pdf.output())


# --- Page Configuration ---
st.set_page_config(page_title="My Heart Health", layout="centered")

# --- Theme Settings (Dark default) ---
theme = st.sidebar.radio("🌓 Choose Theme", ["Dark", "Light"], index=0)
text_color = "#FFFFFF" if theme == "Dark" else "#000000"
bg_color = "#1e1e1e" if theme == "Dark" else "#ffffff"
input_bg = "#333" if theme == "Dark" else "#e0e0e0"

# --- Custom Styling ---
st.markdown(f"""
    <style>
        .stApp, [data-testid="stSidebar"], [data-testid="stHeader"] {{
            background-color: {bg_color};
        }}
        .stApp h1, .stApp h3, .stApp [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] p {{
            color: {text_color} !important;
        }}
        input, select {{
            background-color: {input_bg};
            color: {text_color};
            border: 2px solid red;
            border-radius: 8px;
            padding: 8px;
        }}
        label, .stSelectbox label, .stNumberInput label, .stRadio label, .css-1y4p8pa {{
            color: {text_color} !important;
            font-weight: bold;
        }}
        .stFormSubmitButton button, .stDownloadButton button {{
            background-color: #ff4b4b;
            color: white;
            padding: 10px 20px;
            border-radius: 8px;
            box-shadow: 0 4px 14px rgba(0,0,0,0.15);
            transition: 0.3s;
        }}
        .stFormSubmitButton button:hover, .stDownloadButton button:hover {{
            background-color: #d73838;
            box-shadow: 0 6px 18px rgba(0,0,0,0.2);
        }}
        .result-box {{
            background-color: #fce4ec;
            border-left: 5px solid #e91e63;
            padding: 20px;
            margin: 20px 0;
            border-radius: 12px;
            font-size: 18px;
            color: black;
        }}
        .title-container {{
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 20px;
        }}
        .title-text {{
            font-size: 40px;
            font-family: 'Brush Script MT', cursive;
            font-weight: bold;
            color: {text_color};
        }}
    </style>
""", unsafe_allow_html=True)

# --- Logo & Title ---
try:
    logo_html = f"""
    <div class='title-container'>
        <img src="data:image/png;base64,{base64.b64encode(open('logo.ico', 'rb').read()).decode()}" width="60">
        <div class='title-text'>My Heart Health</div>
    </div>
    """
    st.markdown(logo_html, unsafe_allow_html=True)
except FileNotFoundError:
    st.markdown(f"<h1 style='text-align: center; color:{text_color}'>My Heart Health</h1>", unsafe_allow_html=True)

# --- Input Form ---
with st.form("heart_form"):
    st.markdown("<h3>📝 Enter Your Health Information</h3>", unsafe_allow_html=True)
    age = st.number_input("1. Age (Years)", min_value=18, max_value=120, value=40, step=1)
    sex = st.selectbox("2. Sex", ["Male", "Female"])
    race = st.selectbox(
        "3. Race",
        CATEGORICAL_FEATURES["Race"],
        index=CATEGORICAL_FEATURES["Race"].index("Asian"),
        format_func=lambda r: "Asian (including South Asian)" if r == "Asian" else r,
    )
    weight = st.number_input("4. Weight (kg)", min_value=30.0, max_value=300.0, value=70.0, step=0.5)
    height = st.number_input("5. Height (cm)", min_value=100.0, max_value=250.0, value=170.0, step=0.5)
    smoking = st.selectbox("6. Smoking (at least 100 cigarettes in your life)", YES_NO)
    alcohol = st.selectbox(
        "7. Heavy Alcohol Drinking (men: over 14 drinks a week, women: over 7)", YES_NO
    )
    diabetic = st.selectbox("8. Diabetic", CATEGORICAL_FEATURES["Diabetic"])
    diff_walking = st.selectbox("9. Difficulty Walking or Climbing Stairs", YES_NO)
    physical_activity = st.selectbox("10. Physical Activity (in the past 30 days)", YES_NO, index=1)
    gen_health = st.selectbox("11. General Health", CATEGORICAL_FEATURES["GenHealth"], index=2)
    sleep_time = st.number_input("12. Sleep Time (hours)", min_value=1, max_value=24, value=7)
    stroke = st.selectbox("13. Stroke", YES_NO)
    asthma = st.selectbox("14. Asthma", YES_NO)
    kidney_disease = st.selectbox("15. Kidney Disease", YES_NO)
    skin_cancer = st.selectbox("16. Skin Cancer", YES_NO)

    submitted = st.form_submit_button("🔍 Predict My Heart Risk")

if submitted:
    st.session_state.pop("report", None)
    try:
        input_data = {
            "BMI": calculate_bmi(weight, height),
            "Smoking": smoking,
            "AlcoholDrinking": alcohol,
            "Stroke": stroke,
            "DiffWalking": diff_walking,
            "Sex": sex,
            "AgeCategory": age_to_category(age),
            "Race": race,
            "Diabetic": diabetic,
            "PhysicalActivity": physical_activity,
            "GenHealth": gen_health,
            "SleepTime": sleep_time,
            "Asthma": asthma,
            "KidneyDisease": kidney_disease,
            "SkinCancer": skin_cancer,
        }
        # Kept in the session so the result survives a theme change or download
        st.session_state["report"] = (input_data, predict(input_data))
    except Exception as e:
        st.error(f"Prediction failed: {e}")

if "report" in st.session_state:
    input_data, results = st.session_state["report"]
    ensemble = results["Ensemble"]
    if ensemble["label"] == "High Risk":
        consult = "Your risk is raised. Please talk to a doctor about your heart health."
    else:
        consult = "Your risk is below the high-risk cut-off. If you have symptoms, see a doctor anyway."
    explanation = (
        f"This tool marks {ensemble['threshold']}% and above as high risk. "
        f"The average in the survey data is {AVERAGE_RISK}%."
    )

    st.markdown("<h3>📊 Prediction Result</h3>", unsafe_allow_html=True)
    st.markdown(f"""
        <div class='result-box'>
            <b>{ensemble['label']} ({ensemble['probability']}%)</b><br>
            {consult}<br><br>
            {explanation}<br><br>
            <b>What each model estimated:</b><br>
            {'<br>'.join(f"• {name}: {r['probability']}%" for name, r in results.items() if name != 'Ensemble')}
        </div>
    """, unsafe_allow_html=True)

    st.download_button(
        "📄 Download Full Report (PDF)",
        data=build_report(input_data, results, consult, explanation),
        file_name="heart_risk_report.pdf",
        mime="application/pdf",
    )
    st.caption(DISCLAIMER)
