import streamlit as st
import pandas as pd
from db_utils import init_db

st.set_page_config(page_title="Prediction History", layout="wide")
st.markdown("""
<style>
body { background: linear-gradient(120deg, #fdfbfb 0%, #ebedee 100%) !important; }
.stApp { background-color: #f2faff !important; }
.stDataFrame, .stTable {background-color: #ffffffcc !important; border-radius: 16px !important;}
</style>
""", unsafe_allow_html=True)

st.title(" Prediction History")

conn = init_db()
df = pd.read_sql_query("SELECT * FROM applications ORDER BY timestamp DESC LIMIT 30", conn)
conn.close()

if not df.empty:
    df['Gender'] = df['gender'].map({1: 'Male', 0: 'Female'})
    df['Married'] = df['married'].map({1: 'Yes', 0: 'No'})
    df['Education'] = df['education'].map({1: 'Graduate', 0: 'Not Graduate'})
    df['Self Employed'] = df['self_employed'].map({1: 'Yes', 0: 'No'})
    df['Credit History'] = df['credit_history'].map({1: 'Yes', 0: 'No'})
    df['Property Area'] = df['property_area'].map({0: 'Rural', 1: 'Semiurban', 2: 'Urban'})
    df['Prediction'] = df['prediction'].map({1: 'Approved', 0: 'Denied'})
    show_cols = [
        'timestamp', 'Gender', 'Married', 'dependents', 'Education',
        'Self Employed', 'applicant_income', 'coapplicant_income',
        'loan_amount', 'loan_term', 'Credit History', 'Property Area', 'Prediction'
    ]
    # Only display columns that exist
    show_cols = [col for col in show_cols if col in df.columns]
    # Colorize
    def color_result(val):
        color = '#e7ffe7' if val == 'Approved' else '#ffe7e9'
        return f'background-color: {color}'
    st.subheader("Recent Applications")
    st.dataframe(
        df[show_cols].style.applymap(color_result, subset=['Prediction'])
        .format({'applicant_income': '{:,.0f}',
                 'coapplicant_income': '{:,.0f}',
                 'loan_amount': '{:,.0f}',
                 'loan_term': '{:,.0f}'})
    )
else:
    st.info("No prediction history yet. Submit an application on the main page.")

