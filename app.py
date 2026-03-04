"""
Streamlit web application for Breast Cancer Detection using Hybrid EfficientNet + ViT model.
Multi-page app with Home, Validation, and Model Info pages.
"""

import streamlit as st
from pathlib import Path
import sys

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

# Set page configuration
st.set_page_config(
    page_title='Breast Cancer Detection System',
    page_icon='🔬',
    layout='wide',
    initial_sidebar_state='expanded'
)

# Apply custom styling
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    .stButton>button {
        width: 100%;
        padding: 0.5rem;
        border-radius: 0.5rem;
        font-weight: bold;
    }
    .title-style {
        color: #FF6B6B;
        text-align: center;
    }
    .success-box {
        background-color: #D4EDDA;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28A745;
    }
    .danger-box {
        background-color: #F8D7DA;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #DC3545;
    }
    .info-box {
        background-color: #D1ECF1;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #17A2B8;
    }
    </style>
    """, unsafe_allow_html=True)

# Sidebar
st.sidebar.markdown("# 🔬 Cancer Detection System")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate to:",
    ["🏠 Home", "🔍 Validation", "📊 Model Info"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Model Details")
st.sidebar.info(
    """
    **Hybrid EfficientNet + ViT**
    
    - Dataset: BreaKHis 400X
    - Classes: Benign, Malignant
    - Fusion: Feature-level
    - Target: 99%+ accuracy
    """
)

# Route to pages
if page == "🏠 Home":
    from pages.home import show_home
    show_home()
elif page == "🔍 Validation":
    from pages.validation import show_validation
    show_validation()
else:  # "📊 Model Info"
    from pages.model_info import show_model_info
    show_model_info()
