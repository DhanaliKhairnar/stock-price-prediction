import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# PAGE CONFIG
st.set_page_config(
    page_title="AI Stock Price Prediction",
    layout="wide"
)

# CUSTOM CSS
st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

h1 {
    font-size: 60px !important;
    color: #00FFAA;
    text-align: center;
}

.stock-card {
    background-color: #1E1E2F;
    padding: 20px;
    border-radius: 12px;
    margin-top: 20px;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# LOAD DATA
df = pd.read_csv("../data/prices.csv")

# TITLE
st.markdown(
    "<h1>📈 AI Stock Price Prediction System</h1>",
    unsafe_allow_html=True
)

st.write("Deep Learning based Stock Market Analysis")

# SELECT COMPANY
companies = df['symbol'].unique()

selected_company = st.selectbox(
    "Select Company",
    companies
)

# FILTER DATA
company_data = df[df['symbol'] == selected_company]

# DISPLAY DATA
st.subheader("Company Stock Data")

st.dataframe(company_data.head())

# GRAPH
st.subheader("Closing Price Graph")

fig, ax = plt.subplots(figsize=(15,6))

ax.plot(company_data['close'])

ax.set_xlabel("Time")

ax.set_ylabel("Closing Price")

st.pyplot(fig)