# ============================================================
# Training Script
# Project: Student Exam Score Predictor
# File: src/train.py
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import warnings
warnings.filterwarnings("ignore")


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "student_data.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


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
    Loads the raw student dataset.
    """

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH)

    print("Dataset loaded successfully.")
    print(f"Dataset shape: {df.shape}")

    return df


# ============================================================
# 5. PREPARE DATA
# ============================================================

def prepare_data(df):
    """
    Drops unwanted columns, separates X and y, and removes duplicates.
    """

    data = df.copy()

    for col in DROP_COLUMNS:
        if col in data.columns:
            data = data.drop(col, axis=1)

    if TARGET_COLUMN not in data.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found in dataset."
        )

    duplicate_count = data.duplicated().sum()

    if duplicate_count > 0:
        data = data.drop_duplicates()
        print(f"Removed duplicate rows: {duplicate_count}")

    X = data.drop(TARGET_COLUMN, axis=1)
    y = data[TARGET_COLUMN]

    print("Feature columns:")
    print(X.columns.tolist())

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    return X, y


# ============================================================
# 6. CREATE PREPROCESSOR
# ============================================================

def create_preprocessor():
    """
    Creates preprocessing pipeline.

    Steps:
    1. Fill missing values using median
    2. Scale numerical features
    """

    preprocessor = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    return preprocessor


# ============================================================
# 7. GET MODELS
# ============================================================

def get_models():
    """
    Returns regression models for comparison.
    """

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(random_state=RANDOM_STATE),
        "Lasso Regression": Lasso(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "KNN": KNeighborsRegressor(),
        "SVR": SVR()
    }

    return models


# ============================================================
# 8. TRAIN AND COMPARE MODELS
# ============================================================

def train_and_compare_models(X_train_processed, X_test_processed, y_train, y_test):
    """
    Trains multiple models and compares them using regression metrics.
    """

    models = get_models()

    results = []
    trained_models = {}

    for model_name, model in models.items():
        print(f"Training model: {model_name}")

        model.fit(X_train_processed, y_train)

        trained_models[model_name] = model

        y_pred = model.predict(X_test_processed)

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        results.append({
            "Model": model_name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2_Score": r2
        })

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="R2_Score", ascending=False)

    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    print("\nModel comparison:")
    print(results_df)

    print(f"\nBest model selected: {best_model_name}")

    return best_model_name, best_model, results_df


# ============================================================
# 9. SAVE ARTIFACTS
# ============================================================

def save_artifacts(
    best_model,
    best_model_name,
    preprocessor,
    feature_columns,
    results_df,
    best_metrics
):
    """
    Saves model, preprocessor, feature columns, model bundle, and reports.
    """

    model_path = MODEL_DIR / "student_exam_score_model.pkl"
    preprocessor_path = MODEL_DIR / "preprocessor.pkl"
    feature_columns_path = MODEL_DIR / "feature_columns.pkl"
    bundle_path = MODEL_DIR / "model_bundle.pkl"

    joblib.dump(best_model, model_path)
    joblib.dump(preprocessor, preprocessor_path)
    joblib.dump(feature_columns, feature_columns_path)

    model_bundle = {
        "model": best_model,
        "preprocessor": preprocessor,
        "feature_columns": feature_columns,
        "target_column": TARGET_COLUMN,
        "model_name": best_model_name
    }

    joblib.dump(model_bundle, bundle_path)

    model_comparison_path = REPORT_DIR / "model_comparison.csv"
    results_df.to_csv(model_comparison_path, index=False)

    metrics_path = REPORT_DIR / "best_model_metrics.json"

    with open(metrics_path, "w") as file:
        json.dump(best_metrics, file, indent=4)

    print("\nArtifacts saved successfully.")
    print(f"Model saved at: {model_path}")
    print(f"Preprocessor saved at: {preprocessor_path}")
    print(f"Feature columns saved at: {feature_columns_path}")
    print(f"Model bundle saved at: {bundle_path}")
    print(f"Model comparison saved at: {model_comparison_path}")
    print(f"Best metrics saved at: {metrics_path}")


# ============================================================
# 10. MAIN TRAINING FUNCTION
# ============================================================

def train_pipeline():
    """
    Full training pipeline.
    """

    df = load_data()

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    print("\nTrain-test split completed.")
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)

    preprocessor = create_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print("\nPreprocessing completed.")
    print("X_train_processed shape:", X_train_processed.shape)
    print("X_test_processed shape:", X_test_processed.shape)

    best_model_name, best_model, results_df = train_and_compare_models(
        X_train_processed,
        X_test_processed,
        y_train,
        y_test
    )

    best_y_pred = best_model.predict(X_test_processed)

    best_mae = mean_absolute_error(y_test, best_y_pred)
    best_mse = mean_squared_error(y_test, best_y_pred)
    best_rmse = np.sqrt(best_mse)
    best_r2 = r2_score(y_test, best_y_pred)

    best_metrics = {
        "model_name": best_model_name,
        "mae": float(best_mae),
        "mse": float(best_mse),
        "rmse": float(best_rmse),
        "r2_score": float(best_r2)
    }

    feature_columns = X.columns.tolist()

    save_artifacts(
        best_model=best_model,
        best_model_name=best_model_name,
        preprocessor=preprocessor,
        feature_columns=feature_columns,
        results_df=results_df,
        best_metrics=best_metrics
    )

    print("\nBest Model Final Metrics")
    print("Model:", best_model_name)
    print("MAE:", best_mae)
    print("MSE:", best_mse)
    print("RMSE:", best_rmse)
    print("R2 Score:", best_r2)

    sample_student = pd.DataFrame([{
        "study_hours": 6,
        "attendance": 85,
        "sleep_hours": 7,
        "internet_usage": 3,
        "assignments_completed": 8,
        "previous_score": 75
    }])

    sample_student = sample_student[feature_columns]
    sample_processed = preprocessor.transform(sample_student)
    sample_prediction = best_model.predict(sample_processed)[0]
    sample_prediction = max(0, min(100, float(sample_prediction)))

    print("\nSample prediction test")
    print(f"Predicted Exam Score: {sample_prediction:.2f}")


# ============================================================
# 11. RUN SCRIPT
# ============================================================

if __name__ == "__main__":
    train_pipeline()