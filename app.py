import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Student Mental Health Screener", page_icon="🎓")

@st.cache_resource
def load_assets():
    # These must match the files created by train_model.py
    model = joblib.load('depression_model.pkl')
    encoders = joblib.load('encoders.pkl')
    features = joblib.load('feature_names.pkl')
    return model, encoders, features

try:
    model, encoders, features = load_assets()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

st.title("Mental Health Assessment Tool")

with st.form("ml_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", 18, 50, 21)
        gender = st.selectbox("Gender", encoders['Gender'].classes_)
        degree = st.selectbox("Degree", encoders['Degree'].classes_)
        cgpa = st.slider("CGPA", 0.0, 10.0, 7.5)
        study_hours = st.number_input("Study Hours per Day", 0, 16, 6)
        
    with col2:
        acad_pressure = st.slider("Academic Pressure (1-5)", 1, 5, 3)
        study_sat = st.slider("Study Satisfaction (1-5)", 1, 5, 3)
        sleep = st.selectbox("Sleep Duration", encoders['Sleep Duration'].classes_)
        diet = st.selectbox("Dietary Habits", encoders['Dietary Habits'].classes_)
        fin_stress = st.slider("Financial Stress (1-5)", 1, 5, 2)

    fam_history = st.radio("Family History of Mental Illness?", encoders['Family History of Mental Illness'].classes_)
    suicidal = st.radio("Have you ever had suicidal thoughts?", encoders['Have you ever had suicidal thoughts ?'].classes_)

    submit = st.form_submit_button("Analyze Prediction")

if submit:
    input_dict = {
        'Gender': gender, 'Age': age, 'Academic Pressure': acad_pressure,
        'CGPA': cgpa, 'Study Satisfaction': study_sat, 'Sleep Duration': sleep,
        'Dietary Habits': diet, 'Degree': degree, 
        'Have you ever had suicidal thoughts ?': suicidal,
        'Work/Study Hours': study_hours,
        'Family History of Mental Illness': fam_history,
        'Financial Stress': fin_stress,
        'Profession': 'Student', 'Work Pressure': 0, 'Job Satisfaction': 0 
    }
    input_df = pd.DataFrame([input_dict])
    for col, le in encoders.items():
        if col in input_df.columns:
            try: input_df[col] = le.transform(input_df[col].astype(str))
            except: input_df[col] = 0
    input_df = input_df.reindex(columns=features, fill_value=0)

    prediction = model.predict(input_df)[0]
    
    st.divider()

    if prediction == 1:
        st.warning("### ⚠️ High Risk of Depression Detected")
        st.write("Our analysis suggests you are under significant stress. We strongly recommend trying these activities to help manage your mental well-being:")
        
        tabs = st.tabs(["Physical", "Mental", "Creative"])
        with tabs[0]:
            st.markdown("* **Exercise:** Try a 20-minute workout or yoga today.")
            st.markdown("* **Hydration:** Drink at least 8 glasses of water.")
            st.markdown("* **Nutrition:** Focus on eating healthy, unprocessed foods.")
        with tabs[1]:
            st.markdown("* **Meditation:** Use a 5-minute guided meditation app.")
            st.markdown("* **Deep Breathing:** Practice box breathing (4-4-4-4).")
        with tabs[2]:
            st.markdown("* **Artistic Outlet:** Try painting, sketching, or coloring a Mandala to relax your mind.")
        
        st.info("💡 **Note:** Please consider reaching out to a professional counselor or a trusted mentor.")

    else:
        st.success("### ✅ Low Risk Detected")
        st.write("Great! Your results don't indicate a high risk of depression. However, based on your data, here is how you can stay balanced:")
        
        if acad_pressure >= 4:
            st.write("🔍 **Note on Academic Pressure:** You reported high pressure. Try to break your study sessions into 25-minute blocks (Pomodoro Technique).")
        
        if "Less than 5" in sleep or "5-6" in sleep:
            st.write("🔍 **Note on Sleep:** Improving your sleep to 7+ hours could further boost your mood and CGPA.")
        
        if study_hours > 8:
            st.write("🔍 **Note on Workload:** You are studying many hours! Ensure you take frequent walks to avoid burnout.")

        st.balloons()