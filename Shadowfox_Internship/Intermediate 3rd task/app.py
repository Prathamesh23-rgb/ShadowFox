# 3.Loan Approval Prediction with Machine Learning using Python
# Problem Statement: Loan Approval Prediction poses a critical
# challenge in the fintech sector, necessitating the application of
# Machine Learning to analyze credit history data and construct
# intelligent systems capable of making informed decisions about loan
# approvals. This problem involves delving into various factors such as
# the applicant's financial history, income, credit rating, employment
# status, and other pertinent attributes.
# Dataset link:
# https://drive.google.com/drive/folders/18nheKtzhesFv_M6DB081dc
# mvphQXs7st?usp= sharing

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import sqlite3
import requests
from streamlit_lottie import st_lottie

# --- Modern sidebar, title font, and background CSS ---
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Montserrat:wght@800&display=swap" rel="stylesheet">
<style>
body {
    background: linear-gradient(120deg, #fdfbfb 0%, #ebedee 100%) !important;
}
.stApp { background-color: #f2faff !important; }
section[data-testid="stSidebar"] {
    background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%) !important;
    color: #1a237e !important;
    border-top-right-radius: 30px !important;
    border-bottom-right-radius: 30px !important;
    box-shadow: 0 4px 32px #fcb69e55;
}
.css-1v0mbdj, .css-1r6slb0, .css-1bmxy5t, .css-1wvake5 {
    font-weight: 600 !important;
    color: #222 !important;
    font-size: 1.09em !important;
}
.main-title {
    font-family: 'Montserrat', sans-serif;
    font-size: 2.4em;
    font-weight: 800;
    color: #dd2476;
    letter-spacing: 2px;
    text-shadow: 0 8px 24px #FFCAD4BB;
    padding-bottom: .2em;
}
.stButton>button {
    background: linear-gradient(90deg, #ff512f, #dd2476)!important;
    color: #fff !important; border-radius: 28px !important;
    font-size: 1.15em; font-weight: 600; padding: 0.7em 2.2em !important;
    border: none; transition: .25s; box-shadow: 0 8px 24px #ea97f864;
}
.stButton>button:hover {
    background: linear-gradient(90deg, #43e97b 0%, #38f9d7 100%)!important;
    color: #222!important; transform: scale(1.07);
}
.metric-container {
    background: #f0f3ff;
    border-radius: 14px;
    box-shadow: 0 0 30px 0 rgba(131,58,180,0.13);
    padding: 21px 21px 14px 21px;
    display: inline-block;
    margin-bottom: 1em;
}
.stDataFrame, .stTable {background-color: #ffffffcc !important; border-radius: 16px !important;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">Loan Approval Predictor</div>', unsafe_allow_html=True)
st.markdown("""
<div style='height:8px;background: linear-gradient(90deg,#dd2476,#ff512f 45%,#fcb69f 100%);border-radius:4px;margin-bottom:16px;'></div>
""", unsafe_allow_html=True)

st.markdown("All income values are in **thousands**.")

# --- Lottie feedback animations ---
def load_lottie_url(url):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()
success_lottie = load_lottie_url("https://assets3.lottiefiles.com/packages/lf20_jbrw3hcz.json")
fail_lottie = load_lottie_url("https://assets3.lottiefiles.com/packages/lf20_HpFqiS.json")

# --- Database functions ---
def init_db():
    conn = sqlite3.connect('loan_applications.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            gender INTEGER,
            married INTEGER,
            dependents INTEGER,
            education INTEGER,
            self_employed INTEGER,
            applicant_income REAL,
            coapplicant_income REAL,
            loan_amount REAL,
            loan_term REAL,
            credit_history INTEGER,
            property_area INTEGER,
            prediction INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    return conn

# --- 3x3 Input Grid ---
fields = [
    ('👤 Gender', ['Male', 'Female']),
    ('💍 Married', ['Yes', 'No']),
    ('👪 Dependents', [0, 1, 2, 3]),
    ('🎓 Education', ['Graduate', 'Not Graduate']),
    ('🏢 Self Employed', ['Yes', 'No']),
    ('💰 Applicant Income (in thousands)', 'number'),
    ('🤝 Coapplicant Income (in thousands)', 'number'),
    ('🏦 Loan Amount (in thousands)', 'number'),
    ('🗓 Loan Amount Term (months)', 'number'),
    ('🏅 Credit History', ['Yes', 'No']),
    ('🌇 Property Area', ['Rural', 'Semiurban', 'Urban'])
]

user_inputs = []
for row in range(0, 9, 3):
    cols = st.columns(3)
    for i, col in enumerate(cols):
        idx = row + i
        if idx >= 11: break
        fname, opts = fields[idx]
        with col:
            if isinstance(opts, list):
                val = st.selectbox(fname, opts, key=fname)
            else:
                minval = 1 if 'Term' in fname else 0
                step = 12 if 'Term' in fname else 1
                val = st.number_input(fname, min_value=minval, step=step, key=fname)
            user_inputs.append(val)
cols = st.columns(2)
for i, idx in enumerate(range(9, 11)):
    fname, opts = fields[idx]
    with cols[i]:
        if isinstance(opts, list):
            val = st.selectbox(fname, opts, key=fname)
        else:
            minval = 1 if 'Term' in fname else 0
            step = 12 if 'Term' in fname else 1
            val = st.number_input(fname, min_value=minval, step=step, key=fname)
        user_inputs.append(val)

# --- Encoders for model input ---
gender_map = {'Male': 1, 'Female': 0}
married_map = {'Yes': 1, 'No': 0}
education_map = {'Graduate': 1, 'Not Graduate': 0}
self_employed_map = {'Yes': 1, 'No': 0}
credit_history_map = {'Yes': 1, 'No': 0}
property_area_map = {'Rural': 0, 'Semiurban': 1, 'Urban': 2}

input_array = np.array([[
    gender_map[user_inputs[0]],
    married_map[user_inputs[1]],
    user_inputs[2],
    education_map[user_inputs[3]],
    self_employed_map[user_inputs[4]],
    user_inputs[5],
    user_inputs[6],
    user_inputs[7],
    user_inputs[8],
    credit_history_map[user_inputs[9]],
    property_area_map[user_inputs[10]]
]])

if st.button(" Predict Now", key="modern_predict"):
    model = joblib.load('loan_xgb.model')
    scaler = joblib.load('xgb_scaler.save')
    scaled_input = scaler.transform(input_array)
    prediction = model.predict(scaled_input)[0]

    # Short denial reason
    if user_inputs[5] == 0 and user_inputs[6] == 0:
        reason = "Loan Denied: Income too low or missing."
    elif user_inputs[7] == 0:
        reason = "Loan Denied: Loan amount is zero."
    elif user_inputs[8] < 12:
        reason = "Loan Denied: Loan term is too short."
    else:
        reason = "Loan Denied: Profile does not meet approval criteria."

    # Store in DB
    conn = init_db()
    c = conn.cursor()
    c.execute('''
        INSERT INTO applications (
            gender, married, dependents, education, self_employed, applicant_income,
            coapplicant_income, loan_amount, loan_term, credit_history, property_area, prediction
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        gender_map[user_inputs[0]], married_map[user_inputs[1]], user_inputs[2], education_map[user_inputs[3]],
        self_employed_map[user_inputs[4]], user_inputs[5], user_inputs[6], user_inputs[7], user_inputs[8],
        credit_history_map[user_inputs[9]], property_area_map[user_inputs[10]], int(prediction)
    ))
    conn.commit()
    conn.close()

    # Output result
    if prediction == 1:
        st.markdown("""
        <div class="metric-container">
            <h2 style='color:#2ed573'>✅ Loan Approved!</h2>
            <p>Congratulations! You meet the requirements.</p>
        </div>""", unsafe_allow_html=True)
        st_lottie(success_lottie, height=150)
    else:
        st.markdown(f"""
        <div class="metric-container">
            <h2 style='color:#dd2476'>❌ Loan Denied</h2>
            <p>{reason}</p>
        </div>
        """, unsafe_allow_html=True)
        st_lottie(fail_lottie, height=150)


# --- Show prediction history in separate tab (multipage setup) ---
if "pages" not in st.session_state:
    st.session_state['pages'] = True  # Allows Streamlit to show the sidebar with multi-page navigation

