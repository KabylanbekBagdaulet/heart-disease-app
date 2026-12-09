"""Train and save the Team 41 best model (Logistic Regression baseline).

Same data, split and pipeline as in Team_41_Week3_Modelling.ipynb:
stratified 80/20 split, random_state=42, StandardScaler + LogisticRegression.
Run once:  python train_model.py   ->  creates model.joblib
"""
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

df = pd.read_csv("heart.csv")
X, y = df[FEATURES], df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=2000, random_state=42)),
])
model.fit(X_train, y_train)
print("Test accuracy:", round(accuracy_score(y_test, model.predict(X_test)), 4))  # expected 0.8033

joblib.dump(model, "model.joblib")
print("Saved model.joblib")
