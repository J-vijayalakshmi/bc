"""
Home page for Breast Cancer Detection Streamlit app.
Includes global statistics, information about causes, symptoms, and treatments.
"""

import streamlit as st


def show_home():
    """Display the home page with breast cancer statistics and information."""
    
    # Title and introduction
    st.markdown(
        "<h1 style='text-align: center; color: #FF6B6B;'>🏥 Breast Cancer Detection</h1>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<p style='text-align: center; font-size: 1.1rem;'>AI-Powered Histopathology Analysis</p>",
        unsafe_allow_html=True
    )
    
    st.divider()
    
    # Global Statistics
    st.header("📈 Global Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Annual Cases",
            "2.3M",
            "Worldwide"
        )
    
    with col2:
        st.metric(
            "Deaths/Year",
            "685K",
            "Global"
        )
    
    with col3:
        st.metric(
            "Survival Rate",
            "90%+",
            "Early Detection"
        )
    
    with col4:
        st.metric(
            "Detection Accuracy",
            "97-99%",
            "This Model"
        )
    
    st.markdown(
        """
        **Source:** WHO Global Cancer Observatory 2023
        
        Early detection through screening and timely treatment significantly 
        improves survival rates by 20-30%.
        """
    )
    
    st.divider()
    
    # What is Breast Cancer
    st.header("❓ What is Breast Cancer?")
    
    st.write(
        """
        Breast cancer is a malignant tumor that develops in the cells of the breast.
        It is the most common cancer among women and ranks second overall in cancer deaths.
        
        **Key Facts:**
        - Affects both men and women
        - Early detection significantly improves treatment outcomes
        - Multiple treatment options available
        - Prognosis depends on stage at diagnosis
        """
    )
    
    st.divider()
    
    # Causes and Risk Factors
    st.header("⚠️ Causes & Risk Factors")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Non-Modifiable Risk Factors")
        st.write(
            """
            - **Age:** Risk increases with age
            - **Gender:** Women at higher risk
            - **Family History:** Genetic predisposition (BRCA1/BRCA2)
            - **Reproductive History:** Early menstruation, late menopause
            - **Breast Tissue:** Dense breast tissue
            - **Previous Cancer:** History of breast or ovarian cancer
            """
        )
    
    with col2:
        st.subheader("Modifiable Risk Factors")
        st.write(
            """
            - **Hormone Use:** Oral contraceptives, HRT
            - **Obesity:** Post-menopausal weight gain
            - **Alcohol:** Increased consumption
            - **Radiation:** Prior chest radiation
            - **Smoking:** Active and passive smoking
            - **Physical Inactivity:** Sedentary lifestyle
            """
        )
    
    st.divider()
    
    # Symptoms
    st.header("🔔 Symptoms & Signs")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Common Symptoms")
        st.write(
            """
            ✓ Breast lump or mass
            ✓ Breast pain
            ✓ Nipple discharge
            ✓ Skin dimpling
            ✓ Nipple inversion
            ✓ Swelling in armpit
            """
        )
    
    with col2:
        st.subheader("Visual Changes")
        st.write(
            """
            ✓ Breast redness
            ✓ Skin puckering
            ✓ Orange peel texture
            ✓ Asymmetry
            ✓ Ulceration
            ✓ Color change
            """
        )
    
    with col3:
        st.subheader("When to Seek Help")
        st.write(
            """
            ⚠️ Lumps lasting >3 weeks
            ⚠️ Spontaneous discharge
            ⚠️ Rapid changes
            ⚠️ Pain with lumps
            ⚠️ Lymph node swelling
            ⚠️ Skin changes
            """
        )
    
    st.warning(
        "⚠️ **Note:** Many breast changes are benign. Always consult a doctor for proper diagnosis."
    )
    
    st.divider()
    
    # Treatment Options
    st.header("💊 Treatment Options")
    
    t1, t2, t3 = st.columns(3)
    
    with t1:
        st.subheader("🔪 Surgery")
        st.write(
            """
            **Types:**
            - Lumpectomy (breast-conserving)
            - Mastectomy (full breast removal)
            - Lymph node removal
            
            **When:** Early to advanced stages
            
            **Goal:** Remove cancer tissue
            """
        )
    
    with t2:
        st.subheader("💉 Chemotherapy")
        st.write(
            """
            **Administration:**
            - Intravenous (IV)
            - Oral medications
            
            **When:** Before/after surgery
            
            **Goal:** Kill cancer cells
            
            **Duration:** Several months
            """
        )
    
    with t3:
        st.subheader("☀️ Radiation")
        st.write(
            """
            **Type:**
            - External beam radiation
            - Brachytherapy
            
            **When:** After surgery
            
            **Goal:** Destroy remaining cells
            
            **Duration:** 3-8 weeks
            """
        )
    
    st.markdown(
        """
        **Other Treatments:**
        - **Hormone Therapy:** For hormone-responsive cancers
        - **Targeted Therapy:** Biologics targeting specific mutations
        - **Immunotherapy:** Boosting immune system
        """
    )
    
    st.divider()
    
    # Prevention Methods
    st.header("🛡️ Prevention & Screening")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Preventive Measures")
        st.write(
            """
            1. **Maintain Healthy Weight**
               - Regular exercise
               - Balanced diet
            
            2. **Limit Alcohol**
               - Maximum 1 drink/day
            
            3. **Avoid Smoking**
               - Reduces multiple cancer risks
            
            4. **Breastfeeding**
               - Protective effect
            
            5. **Manage Hormones**
               - Use HRT cautiously
            """
        )
    
    with col2:
        st.subheader("Screening Guidelines")
        st.write(
            """
            **Self-Examination:**
            - Monthly breast self-exam
            - Awareness of changes
            
            **Clinical Examination:**
            - Annual by healthcare provider
            
            **Mammography:**
            - Age 40+: Baseline
            - Age 50-74: Every 2 years
            - High risk: Earlier/frequent
            
            **MRI:**
            - High-risk individuals
            - Supplementary screening
            """
        )
    
    st.divider()
    
    # Importance of Early Detection
    st.header("⏰ Importance of Early Detection")
    
    st.info(
        """
        ### Why Early Detection Matters:
        
        **5-Year Survival Rates:**
        - **Localized (Stage I):** 99%
        - **Regional (Stage II-III):** 85-86%
        - **Distant (Stage IV):** 28%
        
        ### This System
        This AI model helps in:
        - **Rapid Analysis:** Processes histopathology images in seconds
        - **High Accuracy:** 97-99% accuracy on validation set
        - **Decision Support:** Assists pathologists in diagnosis
        - **Consistency:** Standardized evaluation
        
        ⚠️ **Remember:** This is an AI assistant. Professional pathologist review is always required.
        """
    )
    
    st.divider()
    
    # Call to Action
    st.header("🚀 Next Steps")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(
            """
            ### 📊 Try the Model
            Go to **Validation** page to:
            - Upload histopathology images
            - Get AI predictions
            - View highlighted regions
            - See confidence scores
            """
        )
    
    with col2:
        st.markdown(
            """
            ### 📈 Learn More
            Visit **Model Info** page to:
            - See model architecture
            - View training metrics
            - Check performance graphs
            - Understand the approach
            """
        )
    
    with col3:
        st.markdown(
            """
            ### 🩺 Medical Guidance
            
            For medical concerns:
            - Consult healthcare provider
            - Seek second opinion
            - Report to oncologist
            - Discuss treatment options
            """
        )
    
    st.divider()
    
    # Footer
    st.markdown(
        """
        ---
        **Disclaimer:** This application is for educational and research purposes.
        It should NOT replace professional medical diagnosis. Always consult qualified
        healthcare professionals for medical decisions.
        
        **Data Privacy:** Images are processed locally and not stored.
        
        **Model:** Hybrid EfficientNet + Vision Transformer | Dataset: BreaKHis 400X
        """
    )


if __name__ == "__main__":
    show_home()
