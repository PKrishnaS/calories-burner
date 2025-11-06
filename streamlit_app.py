import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# -----------------------------
# Load saved model, scaler, and features
# -----------------------------
with open("model_rf.pkl", "rb") as f:
    model = pickle.load(f)
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open("features.pkl", "rb") as f:
    feature_cols = pickle.load(f)

# -----------------------------
# Streamlit Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Calories Burned Prediction App",
    page_icon="🔥",
    layout="centered"
)

# -----------------------------
# Title and Description
# -----------------------------
st.title("🔥 Calories Burned Prediction")
st.markdown("""
This machine learning app predicts **calories burned** during exercise based on user-specific inputs like duration, heart rate, and body temperature.  
The model used is a **Random Forest Regressor**, trained on real exercise data.
""")

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Enter Your Details")

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
age = st.sidebar.number_input("Age (years)", min_value=10, max_value=90, value=25)
height = st.sidebar.number_input("Height (cm)", min_value=100, max_value=220, value=170)
weight = st.sidebar.number_input("Weight (kg)", min_value=30, max_value=150, value=65)
duration = st.sidebar.number_input("Exercise Duration (minutes)", min_value=1, max_value=120, value=30)
heart_rate = st.sidebar.number_input("Average Heart Rate (bpm)", min_value=60, max_value=200, value=100)
body_temp = st.sidebar.number_input("Body Temperature (°C)", min_value=35.0, max_value=42.0, value=38.0)

# -----------------------------
# Prepare input for prediction
# -----------------------------
gender_val = 1 if gender.lower() == "male" else 0
input_data = np.array([[gender_val, age, height, weight, duration, heart_rate, body_temp]])
input_scaled = scaler.transform(input_data)

# -----------------------------
# Predict Button
# -----------------------------
if st.sidebar.button("🔮 Predict Calories"):
    prediction = model.predict(input_scaled)[0]
    st.success(f"✅ Estimated Calories Burned: **{prediction:.2f} kcal**")

    # -----------------------------
    # Display Input Summary
    # -----------------------------
    st.subheader("📊 Input Summary")
    summary_df = pd.DataFrame({
        "Feature": ["Gender", "Age", "Height", "Weight", "Duration", "Heart Rate", "Body Temp"],
        "Value": [gender, age, height, weight, duration, heart_rate, body_temp]
    })
    st.table(summary_df)

    # -----------------------------
    # Feature Importance Visualization
    # -----------------------------
    st.subheader("📈 Feature Importance (Model Insight)")
    feat_imp = pd.Series(model.feature_importances_, index=feature_cols)
    fig, ax = plt.subplots(figsize=(6, 3))
    feat_imp.sort_values().plot(kind="barh", color="coral", ax=ax)
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Features")
    ax.set_title("Random Forest Feature Importance")
    st.pyplot(fig)

    # -----------------------------
    # Custom Visualization – Calories vs Duration
    # -----------------------------
    st.subheader("⚡ Calories vs Duration Visualization")
    sample_durations = np.linspace(5, 90, 15)
    sample_data = np.tile(input_data, (15, 1))
    sample_data[:, 4] = sample_durations  # change duration
    sample_scaled = scaler.transform(sample_data)
    sample_preds = model.predict(sample_scaled)

    plt.figure(figsize=(6, 3))
    plt.plot(sample_durations, sample_preds, color="green", linewidth=2)
    plt.scatter(duration, prediction, color="red", s=70, label="Your Input")
    plt.title("Calories vs Duration (Predicted Trend)")
    plt.xlabel("Duration (minutes)")
    plt.ylabel("Predicted Calories (kcal)")
    plt.legend()
    st.pyplot(plt)

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.caption("Developed by Team 4 | Machine Learning Project | Department of CSE")
