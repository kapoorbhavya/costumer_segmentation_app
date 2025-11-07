# customer_segmentation_app.py (Enhanced & Presentable)
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Import backend logic
import customer_segmentation2 as backend
from persona_utils import generate_data_driven_persona_safe, generate_detailed_persona

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="🧠 Customer Persona Generator",
    layout="wide",
    page_icon="🧩",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS STYLING ---
st.markdown("""
<style>
    .main {
        background-color: #f9fafc;
        padding: 20px;
        border-radius: 10px;
    }
    .stButton>button {
        color: white;
        background-color: #4CAF50;
        border-radius: 8px;
        height: 3em;
        width: 100%;
        font-size: 16px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #45a049;
        color: white;
    }
    .info-box {
        background-color: #eef5ff;
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 10px;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
</style>
""", unsafe_allow_html=True)

# --- HEADER SECTION ---
st.title("🧠 Customer Persona Generator")
st.markdown("""
Welcome to the **Customer Persona Generator** — a tool that uses K-Means clustering to segment customers 
based on their demographics and spending patterns.  
Simply enter your customer details and let the app predict their cluster & persona! 
""")

# --- SIDEBAR INPUTS ---
st.sidebar.header("🧾 Enter Customer Details")
st.sidebar.markdown("Provide the information below to generate a personalized customer profile.")

gender = st.sidebar.radio("👤 Gender", ["Male", "Female"])
age = st.sidebar.slider("🎂 Age", 15, 100, 30)
income = st.sidebar.slider("💰 Annual Income (k$)", 10.0, 150.0, 60.0)
spending = st.sidebar.slider("🛍️ Spending Score (1–100)", 1.0, 100.0, 50.0)

# --- SIDEBAR ACTION BUTTON ---
generate = st.sidebar.button("✨ Generate Persona")

# --- MAIN CONTENT ---
col1, col2 = st.columns([1.5, 1])

if generate:
    try:
        # Prepare data
        features = np.array([[income, spending]])
        scaled_features = backend.scaler.transform(features)
        cluster_label = backend.km.predict(scaled_features)[0]

        # Generate persona text
        persona_text = generate_data_driven_persona_safe(
            gender_input=gender.lower(),
            age=age,
            income=income,
            spend=spending,
            cluster_label=cluster_label,
            cluster_summary=backend.cluster_summary
        )

        # Short descriptor
        sample_row = {
            'Gender': gender,
            'Age': age,
            'Annual Income (k$)': income,
            'Spending Score (1-100)': spending
        }
        short_persona = generate_detailed_persona(sample_row)

        with col1:
            st.success(f"✅ Assigned to **Cluster {cluster_label}**")
            st.subheader("🧩 Generated Persona")
            st.info(persona_text)
            st.markdown("### 🧠 Quick Summary")
            st.write(short_persona)

        with col2:
            st.subheader("📊 Cluster Summary Overview")
            st.dataframe(backend.cluster_summary.style.background_gradient(cmap="Blues"))

            # Optional: Plot cluster centers
            st.markdown("### 🌀 Cluster Visualization")
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.scatterplot(
                data=backend.df,
                x='Annual Income (k$)',
                y='Spending Score (1-100)',
                hue='cluster',
                palette='viridis',
                alpha=0.6,
                s=60
            )
            ax.scatter(
                backend.km.cluster_centers_[:, 0] * backend.scaler.scale_[0] + backend.scaler.mean_[0],
                backend.km.cluster_centers_[:, 1] * backend.scaler.scale_[1] + backend.scaler.mean_[1],
                c='red', s=200, marker='X', label='Centroids'
            )
            ax.set_title("Customer Segments")
            ax.legend()
            st.pyplot(fig)

    except Exception as e:
        st.error(f"❌ Error: {e}")
else:
    st.markdown("""
    🟢 **Instructions:**  
    - Enter customer details on the left.  
    - Click **“Generate Persona”** to predict their cluster and view a personalized profile.  
    - Explore the interactive cluster visualization on the right.
    """)

# --- FOOTER ---
st.markdown("""
<hr>


""", unsafe_allow_html=True)
