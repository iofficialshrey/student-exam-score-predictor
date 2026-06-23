# ============================================================
# Evaluation Script
# Project: Student Exam Score Predictor
# File: src/evaluate.py
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import warnings
warnings.filterwarnings("ignore")


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "student_data.csv"
MODEL_BUNDLE_PATH = PROJECT_ROOT / "models" / "model_bundle.pkl"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. CONFIGURATION
# ============================================================

TARGET_COLUMN = "exam_score"
DROP_COLUMNS = ["placement_status"]

RANDOM_STATE = 42
TEST_SIZE = 0.2


# ============================================================
# 4. LOAD DATA
# ============================================================

def load_data():
    """
    Loads raw dataset.
    """

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at: {RAW_DATA_PATH}")

    df = pd.read_csv(RAW_DATA_PATH)

    return df


# ============================================================
# 5. LOAD MODEL BUNDLE
# ============================================================

def load_model_bundle():
    """
    Loads saved model bundle.
    """

    if not MODEL_BUNDLE_PATH.exists():
        raise FileNotFoundError(
            f"Model bundle not found at: {MODEL_BUNDLE_PATH}. "
            "Please run python src/train.py first."
        )

    model_bundle = joblib.load(MODEL_BUNDLE_PATH)

    return model_bundle


# ============================================================
# 6. PREPARE TEST DATA
# ============================================================

def prepare_test_data(df, feature_columns):
    """
    Prepares test data using the same split logic as training.
    """

    data = df.copy()

    for col in DROP_COLUMNS:
        if col in data.columns:
            data = data.drop(col, axis=1)

    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

    data = data.drop_duplicates()

    X = data.drop(TARGET_COLUMN, axis=1)
    y = data[TARGET_COLUMN]

    X = X[feature_columns]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    return X_test, y_test


# ============================================================
# 7. EVALUATE MODEL
# ============================================================

def evaluate_model():
    """
    Loads saved model and evaluates it on test data.
    """

    df = load_data()
    model_bundle = load_model_bundle()

    model = model_bundle["model"]
    preprocessor = model_bundle["preprocessor"]
    feature_columns = model_bundle["feature_columns"]
    model_name = model_bundle["model_name"]

    X_test, y_test = prepare_test_data(df, feature_columns)

    X_test_processed = preprocessor.transform(X_test)

    y_pred = model.predict(X_test_processed)

    y_pred = np.clip(y_pred, 0, 100)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("=" * 60)
    print("MODEL EVALUATION REPORT")
    print("=" * 60)

    print(f"Model Name: {model_name}")
    print(f"MAE: {mae}")
    print(f"MSE: {mse}")
    print(f"RMSE: {rmse}")
    print(f"R2 Score: {r2}")

    evaluation_metrics = {
        "model_name": model_name,
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "r2_score": float(r2)
    }

    metrics_path = REPORT_DIR / "evaluation_metrics.json"

    with open(metrics_path, "w") as file:
        json.dump(evaluation_metrics, file, indent=4)

    print(f"\nEvaluation metrics saved at: {metrics_path}")

    comparison_df = pd.DataFrame({
        "Actual_Exam_Score": y_test.values,
        "Predicted_Exam_Score": y_pred
    })

    comparison_path = REPORT_DIR / "actual_vs_predicted.csv"
    comparison_df.to_csv(comparison_path, index=False)

    print(f"Actual vs predicted report saved at: {comparison_path}")

    plt.figure(figsize=(7, 5))
    sns.scatterplot(x=y_test, y=y_pred)
    plt.xlabel("Actual Exam Score")
    plt.ylabel("Predicted Exam Score")
    plt.title(f"Actual vs Predicted - {model_name}")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "actual_vs_predicted.png")
    plt.show()

    residuals = y_test - y_pred

    plt.figure(figsize=(7, 4))
    sns.histplot(residuals, kde=True)
    plt.title("Residual Distribution")
    plt.xlabel("Residuals")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "residual_distribution.png")
    plt.show()

    plt.figure(figsize=(7, 4))
    sns.scatterplot(x=y_pred, y=residuals)
    plt.axhline(y=0, color="red", linestyle="--")
    plt.title("Residuals vs Predicted Values")
    plt.xlabel("Predicted Exam Score")
    plt.ylabel("Residuals")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "residuals_vs_predicted.png")
    plt.show()

    print("\nEvaluation completed successfully.")


# ============================================================
# 8. RUN SCRIPT
# ============================================================

if __name__ == "__main__":
    evaluate_model()