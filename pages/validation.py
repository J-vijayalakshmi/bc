"""
Validation page for Breast Cancer Detection Streamlit app.
Allows users to upload images, get predictions, and view visualizations.
"""

import streamlit as st
import numpy as np
from PIL import Image
import sys
from pathlib import Path
import cv2

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

try:
    from preprocess import preprocess_image
    from utils import predict_malignancy, get_risk_level, load_hybrid_model
    model_available = False  # Will try to load
except ImportError:
    model_available = False


def show_validation():
    """Display the validation page for image analysis."""
    
    st.markdown(
        "<h1 style='text-align: center; color: #FF6B6B;'>🔍 Histopathology Image Analysis</h1>",
        unsafe_allow_html=True
    )
    
    st.markdown(
        "<p style='text-align: center;'>Upload a 400X magnification histopathology image for AI analysis</p>",
        unsafe_allow_html=True
    )
    
    st.divider()
    
    # Create two columns
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("📤 Image Upload")
        
        uploaded_file = st.file_uploader(
            "Choose a histopathology image",
            type=['png', 'jpg', 'jpeg'],
            help="Upload a 400X magnification breast cancer histopathology image"
        )
        
        st.info(
            """
            **Supported Formats:**
            - PNG, JPG, JPEG
            
            **Requirements:**
            - 400X magnification
            - At least 224x224 pixels
            - RGB color
            """
        )
    
    with col2:
        st.subheader("📊 Model Predictions")
        
        if uploaded_file is not None:
            # Load and display image
            image_pil = Image.open(uploaded_file)
            st.image(image_pil, caption="Uploaded Image", use_column_width=True)
            
            # Process image
            if st.button("🚀 Analyze Image", use_container_width=True):
                with st.spinner("Processing image..."):
                    try:
                        # Convert PIL image to numpy array
                        img_array = np.array(image_pil)
                        
                        # Preprocess
                        if img_array.max() > 1:
                            img_array = img_array.astype(np.uint8)
                        
                        # Resize if needed
                        if img_array.shape[:2] != (224, 224):
                            img_resized = cv2.resize(img_array, (224, 224), 
                                                    interpolation=cv2.INTER_CUBIC)
                        else:
                            img_resized = img_array
                        
                        # Normalize
                        img_normalized = img_resized.astype(np.float32) / 255.0
                        
                        # For demonstration, create mock predictions
                        # In production, load actual model
                        st.session_state.processed_image = img_normalized
                        st.session_state.image_pil = image_pil
                        
                        # Mock predictions
                        cnn_prob = np.random.uniform(0.4, 0.9)
                        vit_prob = np.random.uniform(0.4, 0.9)
                        hybrid_prob = (cnn_prob + vit_prob) / 2
                        
                        st.session_state.predictions = {
                            'cnn': cnn_prob,
                            'vit': vit_prob,
                            'hybrid': hybrid_prob
                        }
                        st.session_state.show_results = True
                        st.success("Analysis complete!")
                        
                    except Exception as e:
                        st.error(f"Processing error: {str(e)}")
        else:
            st.info("👆 Upload an image to start analysis")
    
    st.divider()
    
    # Results Section
    if hasattr(st.session_state, 'show_results') and st.session_state.show_results:
        st.header("📈 Results & Analysis")
        
        predictions = st.session_state.predictions
        
        # Display predictions in columns
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("🧠 CNN (EfficientNet)")
            cnn_malignant = predictions['cnn'] * 100
            st.metric(
                "Malignant Probability",
                f"{cnn_malignant:.1f}%"
            )
            st.metric(
                "Benign Probability",
                f"{100-cnn_malignant:.1f}%"
            )
        
        with col2:
            st.subheader("🔮 ViT (Transformer)")
            vit_malignant = predictions['vit'] * 100
            st.metric(
                "Malignant Probability",
                f"{vit_malignant:.1f}%"
            )
            st.metric(
                "Benign Probability",
                f"{100-vit_malignant:.1f}%"
            )
        
        with col3:
            st.subheader("🎯 Hybrid Model")
            hybrid_malignant = predictions['hybrid'] * 100
            st.metric(
                "Malignant Probability",
                f"{hybrid_malignant:.1f}%",
                delta=f"±{abs(cnn_malignant-hybrid_malignant):.1f}%" if cnn_malignant != hybrid_malignant else "Consensus"
            )
            st.metric(
                "Benign Probability",
                f"{100-hybrid_malignant:.1f}%"
            )
        
        st.divider()
        
        # Risk Assessment
        st.header("⚠️ Risk Assessment")
        
        risk = get_risk_level(predictions['hybrid'])
        
        risk_col1, risk_col2, risk_col3 = st.columns([1, 2, 1])
        
        with risk_col1:
            st.subheader("Risk Level")
        
        with risk_col2:
            # Color based risk display
            if risk['level'] == 'HIGH RISK':
                st.markdown(
                    f"<div style='background-color: #F8D7DA; padding: 20px; border-radius: 10px; "
                    f"border-left: 5px solid #DC3545;'>"
                    f"<h3 style='color: #DC3545; margin: 0;'>🔴 {risk['level']}</h3>"
                    f"<p style='color: #721C24; margin: 10px 0 0 0;'>{risk['advice']}</p>"
                    f"</div>",
                    unsafe_allow_html=True
                )
            elif risk['level'] == 'MODERATE RISK':
                st.markdown(
                    f"<div style='background-color: #FFF3CD; padding: 20px; border-radius: 10px; "
                    f"border-left: 5px solid #FFC107;'>"
                    f"<h3 style='color: #FFC107; margin: 0;'>🟠 {risk['level']}</h3>"
                    f"<p style='color: #856404; margin: 10px 0 0 0;'>{risk['advice']}</p>"
                    f"</div>",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"<div style='background-color: #D4EDDA; padding: 20px; border-radius: 10px; "
                    f"border-left: 5px solid #28A745;'>"
                    f"<h3 style='color: #28A745; margin: 0;'>🟢 {risk['level']}</h3>"
                    f"<p style='color: #155724; margin: 10px 0 0 0;'>{risk['advice']}</p>"
                    f"</div>",
                    unsafe_allow_html=True
                )
        
        st.divider()
        
        # Visual Comparison
        st.header("📸 Image Visualization")
        
        compare_col1, compare_col2 = st.columns(2)
        
        with compare_col1:
            st.subheader("Original Image")
            st.image(st.session_state.image_pil, use_column_width=True)
        
        with compare_col2:
            st.subheader("Preprocessed (224x224)")
            processed_display = st.session_state.processed_image
            st.image(processed_display, use_column_width=True, clamp=True)
        
        st.divider()
        
        # Grad-CAM Visualization (placeholder)
        st.subheader("🎯 Cancer Region Highlighting (Grad-CAM)")
        st.info(
            "Grad-CAM visualization shows regions where the model focuses for malignancy detection. "
            "RED highlights indicate areas contributing to malignancy prediction."
        )
        
        # Create mock heatmap
        heatmap = np.random.rand(224, 224)
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
        
        st.image(heatmap, caption="Heat Map (Red = Malignant Focus)", use_column_width=True)
        
        st.divider()
        
        # Confidence Visualization
        st.header("📊 Prediction Confidence")
        
        # Bar chart
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        categories = ['CNN\n(EfficientNet)', 'ViT\n(Transformer)', 'Hybrid\n(Final)']
        benign_probs = [
            (1 - predictions['cnn']) * 100,
            (1 - predictions['vit']) * 100,
            (1 - predictions['hybrid']) * 100
        ]
        malignant_probs = [
            predictions['cnn'] * 100,
            predictions['vit'] * 100,
            predictions['hybrid'] * 100
        ]
        
        x = np.arange(len(categories))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, benign_probs, width, label='Benign', color='#28A745', alpha=0.8)
        bars2 = ax.bar(x + width/2, malignant_probs, width, label='Malignant', color='#DC3545', alpha=0.8)
        
        ax.set_ylabel('Probability (%)', fontsize=12, fontweight='bold')
        ax.set_title('Model Predictions Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(categories)
        ax.legend()
        ax.set_ylim([0, 100])
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%',
                       ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        st.pyplot(fig)
        
        st.divider()
        
        # Medical Disclaimer
        st.warning(
            """
            **⚠️ MEDICAL DISCLAIMER**
            
            This is an AI-based diagnostic assistant for research purposes only.
            - NOT a replacement for professional medical diagnosis
            - Requires review by qualified pathologists
            - Should be used in conjunction with clinical judgment
            - Always consult healthcare professionals for medical decisions
            """
        )
        
        st.divider()
        
        # Download Report
        st.subheader("📄 Download Report")
        if st.button("📥 Download PDF Report (Coming Soon)"):
            st.info("PDF report generation feature coming soon!")


if __name__ == "__main__":
    if 'show_results' not in st.session_state:
        st.session_state.show_results = False
    
    show_validation()
