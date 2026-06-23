STUDENT EXAM SCORE PREDICTOR

A simple end-to-end machine learning project that predicts a student's expected exam score based on study habits, attendance, sleep hours, internet usage, assignment completion, and previous score.

PROJECT OVERVIEW

This project uses a student performance dataset to build a regression model for predicting exam_score.

The project covers the complete local machine learning workflow:

1. Data loading
2. Basic EDA
3. Data preprocessing
4. Model training
5. Model comparison
6. Best model selection
7. Model saving using joblib
8. Prediction script
9. Evaluation script
10. Streamlit web app

PROBLEM TYPE

This is a regression problem.

Target column:
exam_score

Dropped column:
placement_status

The placement_status column was removed because the goal of this project is to predict the numerical exam score, not to classify whether a student is placed or not.

FEATURES USED

The model uses the following input features:

1. study_hours
2. attendance
3. sleep_hours
4. internet_usage
5. assignments_completed
6. previous_score

MODEL COMPARISON

Multiple regression models were trained and compared:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Random Forest
5. Gradient Boosting
6. KNN
7. SVR

The best performing model was selected based on R2 Score and error metrics.

BEST MODEL

Best Model:
SVR

Final Metrics:

MAE: 5.48
MSE: 62.59
RMSE: 7.91
R2 Score: 0.7275

This means the model is wrong by around 5.48 marks on average, and it explains around 72% of the pattern in the exam score.

PROJECT STRUCTURE

student-performance-predictor/

data/
raw/
student_data.csv

notebooks/
01_eda_model_training.ipynb

src/
train.py
predict.py
evaluate.py
data_preprocessing.py

models/
model_bundle.pkl
student_exam_score_model.pkl
preprocessor.pkl
feature_columns.pkl

app/
streamlit_app.py

reports/
model_comparison.csv
best_model_metrics.json
evaluation_metrics.json
actual_vs_predicted.csv
figures/

requirements.txt
readme.txt
.gitignore

IMPORTANT FILES

1. notebooks/01_eda_model_training.ipynb

This notebook was used for EDA, model training, model comparison, and initial model saving.

2. src/train.py

This script trains multiple regression models, selects the best model, and saves the model artifacts.

Run command:

python src/train.py

3. src/predict.py

This script loads the saved model bundle and predicts the exam score for a new student input.

Run command:

python src/predict.py

4. src/evaluate.py

This script loads the saved model and evaluates it on the test data.

Run command:

python src/evaluate.py

5. app/streamlit_app.py

This is the frontend app where users can enter student details and get the predicted exam score.

Run command:

streamlit run app/streamlit_app.py

MODEL ARTIFACTS

The following files are generated inside the models folder:

1. model_bundle.pkl

This is the most important file. It contains:

* trained model
* preprocessor
* feature columns
* target column name
* model name

2. student_exam_score_model.pkl

This contains only the trained model.

3. preprocessor.pkl

This contains the preprocessing pipeline used for missing value handling and scaling.

4. feature_columns.pkl

This stores the exact feature column order used during training.

WHY PREPROCESSOR IS SAVED

The model was trained on processed and scaled data, not raw input data.

So, during prediction, the flow is:

Raw student input
→ Preprocessor
→ Processed input
→ Trained model
→ Predicted exam score

If the preprocessor is not saved and reused, future predictions may become incorrect.

HOW TO RUN THE PROJECT

Step 1: Create and activate virtual environment

python3 -m venv venv
source venv/bin/activate

For Windows:

venv\Scripts\activate

Step 2: Install requirements

pip install -r requirements.txt

Step 3: Train the model

python src/train.py

Step 4: Evaluate the model

python src/evaluate.py

Step 5: Test prediction script

python src/predict.py

Step 6: Run Streamlit app

streamlit run app/streamlit_app.py

SAMPLE INPUT

Example student input:

study_hours: 6
attendance: 85
sleep_hours: 7
internet_usage: 3
assignments_completed: 8
previous_score: 75

SAMPLE OUTPUT

Predicted Exam Score:
98.05

Model Used:
SVR

TOOLS AND LIBRARIES USED

Python
Pandas
NumPy
Matplotlib
Seaborn
Scikit-Learn
Joblib
Streamlit

LEARNING OUTCOME

This project helped me understand how a machine learning model moves from notebook experimentation to a reusable local application.

I learned how to:

1. Train and compare multiple regression models
2. Select the best model based on evaluation metrics
3. Save the trained model and preprocessing pipeline
4. Create a separate prediction script
5. Create a separate training script
6. Create a separate evaluation script
7. Build a simple Streamlit app for user input and prediction

CURRENT STATUS

The project is complete at the local machine learning application level.

Completed:

* EDA notebook
* Model training
* Model comparison
* Best model selection
* Model saving
* Prediction script
* Evaluation script
* Streamlit app
* Local end-to-end testing

NEXT POSSIBLE IMPROVEMENTS

1. Add better error handling
2. Add logging
3. Improve Streamlit UI
4. Add model versioning
5. Add MLflow tracking
6. Deploy the app online
7. Add Docker support
8. Convert the prediction logic into an API using FastAPI
