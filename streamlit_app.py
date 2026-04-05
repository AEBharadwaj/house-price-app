"""
🏠 House Price Predictor — Streamlit App
=========================================
Run locally:
    pip install streamlit joblib scikit-learn pandas numpy
    streamlit run streamlit_app.py

Deploy free:
    Push to GitHub → go to share.streamlit.io → connect repo → done!

Folder structure needed:
    your_project/
    ├── streamlit_app.py
    ├── predict.py
    ├── house_price_model.pkl
    └── model_metadata.pkl
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ── Page config ────────────────────────────────────────────
st.set_page_config(
    page_title="🏠 House Price Predictor",
    page_icon="🏠",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ── Load model ──────────────────────────────────────────────
@st.cache_resource
def load_model():
    model    = joblib.load("house_price_model.pkl")
    metadata = joblib.load("model_metadata.pkl")
    return model, metadata

model, metadata = load_model()

BINARY_COLS   = metadata["binary_cols"]
FURNISH_MAP   = metadata["furnish_map"]
FEATURE_NAMES = metadata["feature_names"]

# ── Prediction function ─────────────────────────────────────
def predict_price(raw: dict) -> float:
    df = pd.DataFrame([raw])
    for col in BINARY_COLS:
        df[col] = df[col].map({"yes": 1, "no": 0})
    df["furnishingstatus"] = df["furnishingstatus"].map(FURNISH_MAP)
    df["area_per_bedroom"] = df["area"] / (df["bedrooms"] + 1)
    df["total_rooms"]      = df["bedrooms"] + df["bathrooms"]
    df["luxury_score"]     = (
        df["airconditioning"] + df["hotwaterheating"] +
        df["basement"] + df["guestroom"] + df["prefarea"]
    )
    X = df[FEATURE_NAMES]
    return float(model.predict(X)[0])

# ── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/real-estate.png", width=80)
    st.title("About")
    st.info(
        "This app predicts house prices using a Machine Learning model "
        "trained on real housing data.\n\n"
        "**Model Accuracy**\n"
        f"- R² Score : `{metadata['test_r2']:.2f}`\n"
        f"- MAE      : `₹{metadata['test_mae']:,.0f}`\n"
        f"- MAPE     : `{metadata['test_mape']:.1f}%`"
    )
    st.markdown("---")
    st.markdown("Built with ❤️ using scikit-learn + Streamlit")

# ── Header ───────────────────────────────────────────────────
st.title("🏠 House Price Predictor")
st.markdown("Fill in your house details below to get an **instant price estimate**.")
st.markdown("---")

# ── Input Form ───────────────────────────────────────────────
st.subheader("🏗️ House Details")

col1, col2 = st.columns(2)

with col1:
    area      = st.number_input("Area (sq ft)", min_value=500, max_value=20000,
                                value=5000, step=100)
    bedrooms  = st.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
    bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4], index=1)
    stories   = st.selectbox("Stories / Floors", [1, 2, 3, 4], index=1)
    parking   = st.selectbox("Parking Spots", [0, 1, 2, 3], index=1)

with col2:
    furnishing      = st.selectbox("Furnishing Status",
                                   ["unfurnished", "semi-furnished", "furnished"],
                                   index=1)
    mainroad        = st.radio("Main Road Access", ["yes", "no"], horizontal=True)
    airconditioning = st.radio("Air Conditioning", ["yes", "no"], horizontal=True)
    prefarea        = st.radio("Preferred Area", ["yes", "no"], horizontal=True)

st.markdown("#### 🔧 Additional Features")
col3, col4, col5 = st.columns(3)
with col3:
    guestroom = st.checkbox("Guest Room")
with col4:
    basement  = st.checkbox("Basement")
with col5:
    hotwaterheating = st.checkbox("Hot Water Heating")

st.markdown("---")

# ── Predict Button ───────────────────────────────────────────
if st.button("🔮 Predict Price", use_container_width=True, type="primary"):

    raw_input = {
        "area"            : area,
        "bedrooms"        : bedrooms,
        "bathrooms"       : bathrooms,
        "stories"         : stories,
        "mainroad"        : mainroad,
        "guestroom"       : "yes" if guestroom else "no",
        "basement"        : "yes" if basement else "no",
        "hotwaterheating" : "yes" if hotwaterheating else "no",
        "airconditioning" : airconditioning,
        "parking"         : parking,
        "prefarea"        : prefarea,
        "furnishingstatus": furnishing,
    }

    with st.spinner("Calculating..."):
        price = predict_price(raw_input)
        low   = price * 0.85
        high  = price * 1.15

    # ── Result Card ─────────────────────────────────────────
    st.success("✅ Prediction Complete!")

    st.markdown(
        f"""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    padding: 30px; border-radius: 15px; text-align: center; color: white;'>
            <p style='font-size:18px; margin:0; opacity:0.9'>Estimated Price</p>
            <h1 style='font-size:52px; margin:10px 0; font-weight:bold'>
                ₹{price:,.0f}
            </h1>
            <p style='font-size:15px; opacity:0.85'>
                Range: ₹{low:,.0f} &nbsp;–&nbsp; ₹{high:,.0f}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("#### 📋 Input Summary")
    summary_df = pd.DataFrame([raw_input]).T.rename(columns={0: "Value"})
    st.dataframe(summary_df, use_container_width=True)

    # ── Feature contribution bar ─────────────────────────────
    st.markdown("#### 📊 Key Price Drivers")
    importance_data = {
        "Area"            : area / 16200,
        "Bathrooms"       : bathrooms / 4,
        "Stories"         : stories / 4,
        "Air Conditioning": 1 if airconditioning == "yes" else 0,
        "Parking"         : parking / 3,
        "Preferred Area"  : 1 if prefarea == "yes" else 0,
        "Furnishing"      : FURNISH_MAP[furnishing] / 2,
    }
    imp_df = pd.DataFrame(
        list(importance_data.items()), columns=["Feature", "Score"]
    ).sort_values("Score", ascending=False)
    st.bar_chart(imp_df.set_index("Feature"))

# ── Footer ───────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "⚠️ This prediction is an estimate based on historical data. "
    "Actual market prices may vary. Consult a real estate professional for final valuation."
)
