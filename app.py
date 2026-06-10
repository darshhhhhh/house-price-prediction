"""
House Price Prediction — Streamlit App
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt

# ── Page config ──────────────────────────────────────
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────
st.markdown("""
<style>
    .main-header {font-size:2.2rem; font-weight:700; color:#1a1a2e; margin-bottom:0.2rem;}
    .sub-header  {font-size:1rem; color:#666; margin-bottom:2rem;}
    .result-box  {background:#f0f8ff; border-left:4px solid #378ADD; padding:1.5rem;
                  border-radius:8px; margin:1rem 0;}
    .result-price{font-size:2.5rem; font-weight:700; color:#378ADD;}
    .metric-card {background:#fff; border:1px solid #e0e0e0; border-radius:8px;
                  padding:1rem; text-align:center;}
    .stButton>button {background:#378ADD; color:white; border:none;
                       border-radius:8px; padding:0.6rem 2rem;
                       font-size:1rem; font-weight:600; width:100%;}
    .stButton>button:hover {background:#185FA5;}
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

@st.cache_resource
def load_artifacts():
    with open(f'{MODELS_DIR}/final_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open(f'{MODELS_DIR}/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open(f'{MODELS_DIR}/feature_info.pkl', 'rb') as f:
        info = pickle.load(f)
    return model, scaler, info

model, scaler, info = load_artifacts()

# ── Header ────────────────────────────────────────────
st.markdown('<div class="main-header">🏠 House Price Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Enter house details below to get an instant price estimate</div>', unsafe_allow_html=True)

m = info['metrics']
c1, c2, c3 = st.columns(3)
c1.metric("Model R² Score",  f"{m['R2']:.4f}",  help="How well the model fits (1.0 = perfect)")
c2.metric("Mean Abs. Error", f"${m['MAE']:,.0f}", help="Average prediction error")
c3.metric("RMSE",            f"${m['RMSE']:,.0f}", help="Root mean squared error")

st.divider()

# ── Input form ────────────────────────────────────────
col_left, col_right = st.columns([1.2, 1])

with col_left:
    st.subheader("House Details")
    col1, col2 = st.columns(2)

    with col1:
        sqft   = st.slider("Living Area (sqft)", 500, 5000, 1800, step=50)
        beds   = st.selectbox("Bedrooms", [2, 3, 4, 5], index=1)
        baths  = st.selectbox("Bathrooms", [1.0, 1.5, 2.0, 2.5, 3.0], index=2)
        garage = st.selectbox("Garage Cars", [0, 1, 2, 3], index=2)
        yr     = st.slider("Year Built", 1950, 2023, 2000)

    with col2:
        lot    = st.slider("Lot Area (sqft)", 2000, 25000, 8500, step=100)
        neigh  = st.selectbox("Neighborhood", ['A', 'B', 'C', 'D'],
                              format_func=lambda x: {'A':'A — Standard','B':'B — Premium','C':'C — Budget','D':'D — Economy'}[x])
        cond   = st.slider("Overall Condition (1–5)", 1, 5, 3)
        pool   = st.checkbox("Has Pool")
        fire   = st.checkbox("Has Fireplace", value=True)

    predict_btn = st.button("🔮  Predict Price")

# ── Prediction ────────────────────────────────────────
with col_right:
    st.subheader("Prediction")

    if predict_btn:
        neigh_enc = {'A': 0, 'B': 1, 'C': 2, 'D': 3}[neigh]
        house_age   = 2024 - yr
        total_rooms = beds + baths
        is_new      = int(house_age < 10)
        large_house = int(sqft > 2500)
        premium     = int(neigh == 'B')

        row = pd.DataFrame([{
            'sqft_living':       sqft,
            'bedrooms':          beds,
            'bathrooms':         baths,
            'garage_cars':       garage,
            'lot_area':          lot,
            'overall_condition': cond,
            'has_pool':          int(pool),
            'has_fireplace':     int(fire),
            'house_age':         house_age,
            'total_rooms':       total_rooms,
            'is_new':            is_new,
            'large_house':       large_house,
            'premium_neigh':     premium,
            'neighborhood_enc':  neigh_enc,
        }])

        row_sc = scaler.transform(row)
        price  = model.predict(row_sc)[0]
        lo, hi = price * 0.93, price * 1.07

        st.markdown(f"""
        <div class="result-box">
            <div style="font-size:0.9rem;color:#666;margin-bottom:4px">Estimated Sale Price</div>
            <div class="result-price">${price:,.0f}</div>
            <div style="font-size:0.85rem;color:#888;margin-top:6px">
                Likely range: <strong>${lo:,.0f}</strong> – <strong>${hi:,.0f}</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Mini bar chart of key inputs
        fig, ax = plt.subplots(figsize=(5, 3))
        fig.patch.set_alpha(0)
        ax.set_facecolor('none')
        labels = ['Sqft/100', 'Bedrooms', 'Bathrooms', 'Garage', 'Condition']
        vals   = [sqft/100, beds, baths, garage, cond]
        bars   = ax.barh(labels, vals, color='#378ADD', alpha=0.8)
        ax.spines[:].set_visible(False)
        ax.set_xlabel('Value', color='#888', fontsize=9)
        ax.tick_params(colors='#888', labelsize=9)
        ax.set_title('Your House at a Glance', color='#333', fontsize=10, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    else:
        st.info("👈 Fill in the details and click **Predict Price**")

        # Show feature importance if available
        plot_path = os.path.join(os.path.dirname(__file__), 'plots', '05_feature_importance.png')
        if os.path.exists(plot_path):
            st.image(plot_path, caption="Feature Importance", use_column_width=True)

st.divider()
st.caption(f"Model: {info['best_model_name']}  •  Trained on 1,500 house records  •  R² = {m['R2']:.4f}")
