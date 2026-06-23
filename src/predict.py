# ============================================================
# Prediction Script
# Project: Student Exam Score Predictor
# File: src/predict.py
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import joblib
from pathlib import Path


# ============================================================
# 2. SET PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_BUNDLE_PATH = PROJECT_ROOT / "models" / "model_bundle.pkl"


# ============================================================
# 3. LOAD MODEL BUNDLE
# ============================================================

def load_model_bundle():
    """
    Loads the saved model bundle.

    The model bundle contains:
    1. Trained model
    2. Preprocessor
    3. Feature column order
    4. Target column name
    5. Model name
    """

    if not MODEL_BUNDLE_PATH.exists():
        raise FileNotFoundError(
            f"Model bundle not found at: {MODEL_BUNDLE_PATH}. "
            "Please run the notebook and save the model bundle first."
        )

    model_bundle = joblib.load(MODEL_BUNDLE_PATH)

    return model_bundle


# ============================================================
# 4. PREDICTION FUNCTION
# ============================================================

def predict_exam_score(input_data):
    """
    Takes student details as a dictionary and returns predicted exam score.

    Example input:

    {
        "study_hours": 6,
        "attendance": 85,
        "sleep_hours": 7,
        "internet_usage": 3,
        "assignments_completed": 8,
        "previous_score": 75
    }
    """

    model_bundle = load_model_bundle()

    model = model_bundle["model"]
    preprocessor = model_bundle["preprocessor"]
    feature_columns = model_bundle["feature_columns"]
    model_name = model_bundle["model_name"]

    input_df = pd.DataFrame([input_data])

    input_df = input_df[feature_columns]

    input_processed = preprocessor.transform(input_df)

    prediction = model.predict(input_processed)[0]

    prediction = float(prediction)

    prediction = max(0, min(100, prediction))

    result = {
        "model_name": model_name,
        "predicted_exam_score": round(prediction, 2)
    }

    return result


# ============================================================
# 5. TEST THE PREDICTION SCRIPT
# ============================================================

if __name__ == "__main__":

    sample_student = {
        "study_hours": 6,
        "attendance": 85,
        "sleep_hours": 7,
        "internet_usage": 3,
        "assignments_completed": 8,
        "previous_score": 75
    }

    result = predict_exam_score(sample_student)

    print("Prediction Result:")
    print(result)