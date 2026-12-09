import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Check", page_icon="❤️", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

EXAMPLES = {
    "Example A (sick profile)": dict(age=58, sex=1, cp=0, trestbps=130, chol=250, fbs=0, restecg=1,
                                      thalach=130, exang=1, oldpeak=2.0, slope=1, ca=1, thal=3),
    "Example B (healthy profile)": dict(age=45, sex=0, cp=2, trestbps=120, chol=230, fbs=0, restecg=1,
                                         thalach=170, exang=0, oldpeak=0.0, slope=2, ca=0, thal=2),
}
DEFAULTS = EXAMPLES["Example B (healthy profile)"]

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def fill(example):
    for k, v in EXAMPLES[example].items():
        st.session_state[k] = v


st.title("❤️ Heart Disease Check")
st.write(
    "Enter the results of a routine check-up and the app predicts whether the patient "
    "is likely to have heart disease. Model: Logistic Regression trained on the UCI Heart "
    "Disease data (303 patients) by Team 41; test accuracy 0.80, 5-fold CV 0.83."
)

c1, c2 = st.columns(2)
c1.button("Fill Example A (sick profile)", on_click=fill, args=("Example A (sick profile)",), use_container_width=True)
c2.button("Fill Example B (healthy profile)", on_click=fill, args=("Example B (healthy profile)",), use_container_width=True)

st.subheader("Patient data")
col1, col2 = st.columns(2)
with col1:
    st.number_input("Age (years)", 20, 90, key="age")
    st.selectbox("Sex", [1, 0], format_func=lambda v: "Male" if v == 1 else "Female", key="sex")
    st.selectbox("Chest pain type (cp)", [0, 1, 2, 3],
                 format_func=lambda v: f"{v}" + (" (most common in sick patients)" if v == 0 else ""), key="cp")
    st.number_input("Resting blood pressure (mm Hg)", 80, 220, key="trestbps")
    st.number_input("Cholesterol (mg/dl)", 100, 600, key="chol")
    st.selectbox("Fasting blood sugar > 120 mg/dl", [0, 1], format_func=lambda v: "Yes" if v else "No", key="fbs")
    st.selectbox("Resting ECG result (restecg)", [0, 1, 2], key="restecg")
with col2:
    st.number_input("Maximum heart rate (bpm)", 60, 220, key="thalach")
    st.selectbox("Angina during exercise (exang)", [0, 1], format_func=lambda v: "Yes" if v else "No", key="exang")
    st.number_input("ST depression (oldpeak)", 0.0, 7.0, step=0.1, key="oldpeak")
    st.selectbox("Slope of ST segment (slope)", [0, 1, 2], key="slope")
    st.selectbox("Major vessels coloured (ca)", [0, 1, 2, 3], key="ca")
    st.selectbox("Thalassemia result (thal)", [1, 2, 3], key="thal")

if st.button("Predict", type="primary", use_container_width=True):
    X = pd.DataFrame([{f: st.session_state[f] for f in FEATURES}])
    # In this dataset target 0 = heart disease, 1 = no heart disease
    p_disease = model.predict_proba(X)[0][list(model.classes_).index(0)]
    if model.predict(X)[0] == 0:
        st.error(f"Prediction: **Heart disease likely** (probability {p_disease:.0%})")
    else:
        st.success(f"Prediction: **No heart disease** (probability of disease {p_disease:.0%})")
    st.progress(float(p_disease), text=f"Probability of heart disease: {p_disease:.0%}")

st.caption("Educational project for Introduction to Machine Learning (KBTU). Not medical advice. "
           "Known limitation: the model misses some sick patients with atypical symptoms "
           "(no angina, chest pain type 1-3).")
