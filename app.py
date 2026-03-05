import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(
    page_title="Heart Disease AI",
    page_icon="coeur3.png",
    layout="wide"
)

# -------- MODEL --------
@st.cache_resource
def load_model():
    model = joblib.load("xgb_model.pkl")
    return model

model = load_model()

# -------- STYLE --------
st.markdown("""
<style>

.main {
background-color:#f6f9fc;
color:#1D3557;
}

.title{
font-size:40px;
font-weight:700;
color:#1D3557;
text-align:center;
margin-bottom:10px;
}

.subtitle{
text-align:center;
color:#6c757d;
margin-bottom:40px;
}

.card{
background:white;
color:#1D3557;
font-size:20px;
font-weight:700;
padding:10px;
border-radius:16px;
box-shadow:0 8px 30px rgba(0,0,0,0.08);
text-align:center;
}

.stButton>button{
background:#E63946;
color:white;
font-weight:600;
border:none;
border-radius:10px;
padding:12px 25px;
width:100%;
font-size:18px;
transition:0.3s;
}

.stButton>button:hover{
background:#c1121f;
}

.result-box{
padding:25px;
border-radius:15px;
font-size:22px;
font-weight:600;
text-align:center;
}

.metric-card{
background:white;
padding:18px;
border-radius:12px;
box-shadow:0 6px 20px rgba(0,0,0,0.05);
text-align:center;
font-weight:700;
font-size:18px;
color:#1D3557;
border-left:6px solid #E63946;
}

label{
color:#1D3557 !important;
font-weight:600;
font-size:15px;
}

h3{
color:#1D3557;
font-weight:700;
}

</style>
""", unsafe_allow_html=True)

# -------- HEADER --------
st.markdown(
"""
<div class="title">❤️ AI Heart Disease Detection System </div>
<div class="subtitle">Evaluation du risque cardiovasculaire basée sur le Machine Learning</div>
""",
unsafe_allow_html=True
)

# -------- INFO CARDS --------
m1,m2,m3 = st.columns(3)

with m1:
    st.markdown('<div class="metric-card">🧠 Modèle: XGBoost</div>',unsafe_allow_html=True)

with m2:
    st.markdown('<div class="metric-card">📊 Dataset: UCI Heart Disease</div>',unsafe_allow_html=True)

with m3:
    st.markdown('<div class="metric-card">⚡ Outil de support médical</div>',unsafe_allow_html=True)

st.write("")

# -------- MAIN LAYOUT --------
col1,col2 = st.columns([1,1])

# -------- INPUT CARD --------
with col1:

    st.markdown('<div class="card"> Informations du patient',unsafe_allow_html=True)

    age = st.slider("Age",20,90)

    sex = st.selectbox(
        "Sex",
        options=[0,1],
        format_func=lambda x: {
            0:"Female",
            1:"Male"
        }[x]
    )

    chest = st.selectbox(
        "Chest Pain Type",
        [1, 2, 3, 4]
    )

    max_hr = st.slider(
        "Max Heart Rate",
        60,220
    )

    angina = st.selectbox(
        "Exercise Angina",
        options=[0, 1],
        format_func=lambda x: {
            0: "No",
            1:"Yes"
        }[x]
    )

    st_dep = st.slider(
        "ST Depression",
        0.0,6.0
    )

    slope = st.selectbox(
        "Slope of ST",
        [1, 2]
    )

    vessels = st.selectbox(
        "Number of Vessels Fluro",
        [0,1,2,3]
    )

    thallium = st.slider(
        "Thallium Test",
        min_value=1,
        max_value=7
    )

    predict = st.button("Predire le risque cardiovasculaire")

    st.markdown('</div>',unsafe_allow_html=True)


# -------- PREDICTION --------
if predict:

    new_data = pd.DataFrame([{
      "Age":age,
        "Sex":sex,
        "Chest pain type":chest,
        "Max HR":max_hr,
        "Exercise angina":angina,
        "ST depression": st_dep,
        "Slope of ST":slope,
        "Number of vessels fluro":vessels,
        "Thallium":thallium
    }])

    prediction = model.predict_proba(new_data)[0][1]

    with col2:

        st.markdown('<div class="card"> Diagnostic',unsafe_allow_html=True)

        risk = prediction*100

        st.metric("Risque cardiovasculaire",f"{risk:.2f}%")

        if prediction > 0.5:
          st.markdown("""
          <div style="
        background: linear-gradient(135deg, #ff0000 0%, #c1121f 100%);
        border-radius: 14px;
        padding: 20px 28px;
        text-align: center;
        box-shadow: 0 6px 24px rgba(230,57,70,0.4);
        animation: pulse 1.5s infinite;
    ">
        <div style="font-size:36px;">⚠️</div>
        <div style="color:white; font-size:22px; font-weight:700; letter-spacing:1px;">
            Risque élevé de maladie du cœur
        </div>
        <div style="color:rgba(255,255,255,0.75); font-size:14px; margin-top:6px;">
            Consultation médicale recommandée
        </div>
    </div>
    <style>
    @keyframes pulse {
        0%   { box-shadow: 0 0 0 0 rgba(230,57,70,0.5); }
        70%  { box-shadow: 0 0 0 14px rgba(230,57,70,0); }
        100% { box-shadow: 0 0 0 0 rgba(230,57,70,0); }
    }
    </style>
    """, unsafe_allow_html=True)
        else:
            st.markdown("""
    <div style="
        background: linear-gradient(135deg, #1db954 0%, #0a7a36 100%);
        border-radius: 14px;
        padding: 20px 28px;
        text-align: center;
        box-shadow: 0 6px 24px rgba(29,185,84,0.35);
    ">
        <div style="font-size:36px;">✅</div>
        <div style="color:white; font-size:22px; font-weight:700; letter-spacing:1px;">
            Faible risque de maladie du cœur
        </div>
        <div style="color:rgba(255,255,255,0.75); font-size:14px; margin-top:6px;">
            Continuez à prendre soin de vous
        </div>
    </div>
    """, unsafe_allow_html=True)

# -------- FOOTER --------
st.write("")
st.markdown(
"""
<center style="color:gray">
AI Medical Decision Support Tool • Portfolio Project
</center>
""",
unsafe_allow_html=True
)
