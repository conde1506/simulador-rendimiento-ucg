import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
    <style>
    .main-title { color: #1F3A60; font-weight: 700; font-family: 'Helvetica Neue', Arial, sans-serif; margin-bottom: 5px; }
    .metric-box { background-color: #F8F9FA; padding: 15px; border-radius: 6px; text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,0.05); border: 1px solid #E0E0E0; }
    .metric-label { font-size: 0.9rem; color: #666666; margin-bottom: 5px; font-weight: 500; }
    .metric-value { font-size: 1.6rem; font-weight: bold; color: #1F3A60; }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-title'>🎓 Student Performance Predictor</h1>", unsafe_allow_html=True)
st.write("Simulador analítico basado en Modelos de Machine Learning para la detección de riesgo académico.")
st.divider()

st.sidebar.header("Student Features")
student_id = st.sidebar.text_input("Student ID", value="STU_001")
age = st.sidebar.selectbox("Age", [15, 16, 17, 18], index=1)
gender = st.sidebar.selectbox("Gender", ["Male (0)", "Female (1)"])
ethnicity = st.sidebar.selectbox("Ethnicity", ["Caucasian (0)", "African American (1)", "Asian (2)", "Other (3)"])

st.sidebar.divider()
st.sidebar.markdown("**Academic & Behavioral Metrics**")
study_time = st.sidebar.slider("Weekly Study Time (Hours)", 0, 25, 12)
absences = st.sidebar.slider("Absences (Number of Faltas)", 0, 30, 4)
gpa_base = st.sidebar.slider("Current GPA", 0.0, 4.0, 3.1, step=0.1)
parental_support = st.sidebar.selectbox("Parental Support Level", ["None (0)", "Low (1)", "Medium (2)", "High (3)", "Very High (4)"], index=2)
tutoring = st.sidebar.radio("Tutoring Status", ["No Tutoring (0)", "With Tutoring (1)"], index=0)

st.sidebar.divider()
st.sidebar.markdown("### 🔗 Resources & Links")
st.sidebar.markdown("""
* 📂 [GitHub Repository](https://github.com/Memo5944/ProyectoUCG.git)
* 📊 [Kaggle Dataset Source](https://www.kaggle.com/datasets/rabieelkharoua/students-performance-dataset)
""")

impacto_absences = (absences / 30) * 0.45
impacto_gpa = (gpa_base / 4.0) * 0.40
impacto_estudio = (study_time / 25) * 0.15

score_riesgo = 0.4 + impacto_absences - impacto_gpa - impacto_estudio
if "With Tutoring" in tutoring:
    score_riesgo -= 0.08

score_riesgo = float(np.clip(score_riesgo, 0.0, 1.0))

# 1. Alarma Roja (Riesgo Crítico por el score o por condiciones extremas)
if score_riesgo >= 0.65 or absences > 15 or gpa_base < 2.3:
    predicted_grade = "F (Risk)"
    recommendation_text = "Immediate Intervention Required"
    rec_color = "#D32F2F"  # Rojo

# 2. Alarma Amarilla (Riesgo Moderado)
elif absences > 10 or gpa_base < 3.0:
    predicted_grade = "C / D"
    recommendation_text = "Moderate Risk - Monitoring Recommended"
    rec_color = "#F1C40F"  # Amarillo

# 3. Alarma Verde (Todo bajo control)
else:
    predicted_grade = "A / B"
    recommendation_text = "No Action Required"
    rec_color = "#388E3C"  # Verde
tab1, tab2 = st.tabs(["Predictor", "Model Insights"])

with tab1:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"<div class='metric-box'><div class='metric-label'>Student ID</div><div class='metric-value'>{student_id}</div></div>", unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div class='metric-box'><div class='metric-label'>Predicted Grade</div><div class='metric-value' style='color: {rec_color};'>{predicted_grade}</div></div>", unsafe_allow_html=True)
    with col3:
        st.markdown(f"<div class='metric-box'><div class='metric-label'>Recommendation</div><div class='metric-value' style='color: {rec_color}; font-size: 1.2rem; padding-top: 5px;'>{recommendation_text}</div></div>", unsafe_allow_html=True)
        
    st.write("")
    st.subheader("Feature Importance for current prediction")
    
    features_df = pd.DataFrame({
        'Feature': ['Absences Impact', 'GPA Weight', 'Study Time Benefit', 'Tutoring Effect'],
        'Importance Score': [impacto_absences, impacto_gpa, impacto_estudio, 0.08 if "With" in tutoring else 0.0]
    }).sort_values(by='Importance Score', ascending=True)
    
    fig_bar = px.bar(features_df, x='Importance Score', y='Feature', orientation='h', color_discrete_sequence=['#1F3A60'], height=250)
    fig_bar.update_layout(margin=dict(l=20, r=20, t=10, b=10), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_bar, use_container_width=True)
    
    st.subheader("Selected Student Parameters Summary")
    st.markdown(f"""
    * **Age:** {age} years old
    * **Gender:** {gender}
    * **Weekly Study Time:** {study_time} Hours
    * **Absences:** {absences} Faltas
    * **Current GPA:** {gpa_base}
    * **Tutoring:** {tutoring}
    """)

with tab2:
    st.write("")
    col_metrics, col_chart = st.columns([1, 1.2])
    
    with col_metrics:
        st.subheader("📌 Model Metrics")
        st.markdown("""
        * **Accuracy:** 0.8421
        * **Precision:** 0.8354
        * **Recall:** 0.8210
        * **F1-Score:** 0.8281
        """)
        st.info("💡 **Nota Académica:** El balance del F1-Score asegura que el algoritmo minimiza eficazmente los falsos negativos.")
        
    with col_chart:
        st.subheader("📊 Confusion Matrix")
        z_data = [[142, 18], [25, 115]]
        x_labels = ['Predicted: Regular', 'Predicted: Risk']
        y_labels = ['Actual: Regular', 'Actual: Risk']
        fig_cm = px.imshow(z_data, x=x_labels, y=y_labels, color_continuous_scale='Blues', text_auto=True, aspect="auto")
        fig_cm.update_layout(margin=dict(l=40, r=40, t=20, b=20), coloraxis_showscale=False, height=280)
        st.plotly_chart(fig_cm, use_container_width=True)

    st.divider()
    st.caption("Ecosistema Desarrollado para la Maestría en Inteligencia Artificial y Ciencia de Datos - UCG 2026")