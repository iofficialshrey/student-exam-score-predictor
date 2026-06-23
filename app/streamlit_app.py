# ============================================================
# Streamlit App
# Project: Student Exam Score Predictor
# File: app/streamlit_app.py
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import sys
from pathlib import Path

import streamlit as st


# ============================================================
# 2. SET PROJECT PATH
# ============================================================

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent

sys.path.append(str(PROJECT_ROOT))


# ============================================================
# 3. IMPORT PREDICTION FUNCTION
# ============================================================

from src.predict import predict_exam_score


# ============================================================
# 4. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Student Exam Score Predictor",
    page_icon="🎓",
    layout="centered"
)


# ============================================================
# 5. APP TITLE
# ============================================================

st.title("🎓 Student Exam Score Predictor")

st.write(
    "This app predicts a student's expected exam score based on study habits, "
    "attendance, sleep, internet usage, assignment completion, and previous score."
)


# ============================================================
# 6. USER INPUT FORM
# ============================================================

st.header("Enter Student Details")

with st.form("student_score_prediction_form"):

    study_hours = st.slider(
        "Study Hours",
        min_value=0,
        max_value=12,
        value=6,
        step=1
    )

    attendance = st.slider(
        "Attendance (%)",
        min_value=0,
        max_value=100,
        value=85,
        step=1
    )

    sleep_hours = st.slider(
        "Sleep Hours",
        min_value=0,
        max_value=12,
        value=7,
        step=1
    )

    internet_usage = st.slider(
        "Internet Usage Hours",
        min_value=0,
        max_value=12,
        value=3,
        step=1
    )

    assignments_completed = st.slider(
        "Assignments Completed",
        min_value=0,
        max_value=20,
        value=8,
        step=1
    )

    previous_score = st.slider(
        "Previous Score",
        min_value=0,
        max_value=100,
        value=75,
        step=1
    )

    submitted = st.form_submit_button("Predict Exam Score")


# ============================================================
# 7. MAKE PREDICTION
# ============================================================

if submitted:

    student_input = {
        "study_hours": study_hours,
        "attendance": attendance,
        "sleep_hours": sleep_hours,
        "internet_usage": internet_usage,
        "assignments_completed": assignments_completed,
        "previous_score": previous_score
    }

    result = predict_exam_score(student_input)

    predicted_score = result["predicted_exam_score"]
    model_name = result["model_name"]

    st.subheader("Prediction Result")

    st.success(f"Predicted Exam Score: {predicted_score}")

    st.write(f"Model Used: **{model_name}**")

    st.progress(int(predicted_score))

    if predicted_score >= 85:
        st.info("Performance Level: Excellent")
    elif predicted_score >= 70:
        st.info("Performance Level: Good")
    elif predicted_score >= 50:
        st.warning("Performance Level: Average")
    else:
        st.error("Performance Level: Needs Improvement")

    st.write("### Input Summary")

    st.dataframe(
        {
            "Feature": list(student_input.keys()),
            "Value": list(student_input.values())
        },
        use_container_width=True
    )


# ============================================================
# 8. FOOTER
# ============================================================

st.markdown("---")
st.caption("Built using Scikit-Learn, Joblib, and Streamlit.")