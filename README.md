# Heart Disease Check — Team 41 (Intro to ML, KBTU)

Streamlit app for the final exam. Model: Logistic Regression (StandardScaler + LogisticRegression
pipeline), same split as the project (stratified 80/20, random_state = 42). Test accuracy 0.8033, 5-fold CV 0.8309.

Files: `app.py` (the app), `model.joblib` (saved model, loaded by the app, no retraining),
`requirements.txt`, `train_model.py` + `heart.csv` (how the model was trained).

Run locally (backup for the exam):
    pip install -r requirements.txt
    streamlit run app.py

In the data, target 0 = heart disease, 1 = no heart disease.
