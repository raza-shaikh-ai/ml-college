import streamlit as st
import pandas as pd
import joblib

lr_model = joblib.load("logistic_regression_model.pkl")
svm_model = joblib.load("svm_model.pkl")
knn_model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Heart Disease Prediction System")

examples = {
    "Custom Input": {
        "age": 45,
        "sex": 1,
        "cp": 0,
        "trestbps": 120,
        "chol": 200,
        "fbs": 0,
        "restecg": 1,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 1,
        "ca": 0,
        "thal": 2,
    },
    "Example 1": {
        "age": 52,
        "sex": 1,
        "cp": 0,
        "trestbps": 125,
        "chol": 212,
        "fbs": 0,
        "restecg": 1,
        "thalach": 168,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 2,
        "ca": 2,
        "thal": 3,
    },
    "Example 2": {
        "age": 58,
        "sex": 0,
        "cp": 0,
        "trestbps": 100,
        "chol": 248,
        "fbs": 0,
        "restecg": 0,
        "thalach": 122,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 1,
        "ca": 0,
        "thal": 2,
    },
    "Example 3": {
        "age": 50,
        "sex": 0,
        "cp": 1,
        "trestbps": 120,
        "chol": 244,
        "fbs": 0,
        "restecg": 1,
        "thalach": 162,
        "exang": 0,
        "oldpeak": 1.1,
        "slope": 2,
        "ca": 0,
        "thal": 2,
    },
    "Example 4": {
        "age": 67,
        "sex": 1,
        "cp": 0,
        "trestbps": 160,
        "chol": 286,
        "fbs": 0,
        "restecg": 0,
        "thalach": 108,
        "exang": 1,
        "oldpeak": 1.5,
        "slope": 1,
        "ca": 3,
        "thal": 2,
    },
    "Example 5": {
        "age": 44,
        "sex": 1,
        "cp": 0,
        "trestbps": 120,
        "chol": 169,
        "fbs": 0,
        "restecg": 1,
        "thalach": 144,
        "exang": 1,
        "oldpeak": 2.8,
        "slope": 0,
        "ca": 0,
        "thal": 1,
    },
    "Example 6": {
        "age": 42,
        "sex": 1,
        "cp": 2,
        "trestbps": 120,
        "chol": 240,
        "fbs": 1,
        "restecg": 1,
        "thalach": 194,
        "exang": 0,
        "oldpeak": 0.8,
        "slope": 0,
        "ca": 0,
        "thal": 3,
    },
    "Example 7": {
        "age": 35,
        "sex": 1,
        "cp": 0,
        "trestbps": 120,
        "chol": 198,
        "fbs": 0,
        "restecg": 1,
        "thalach": 130,
        "exang": 1,
        "oldpeak": 1.6,
        "slope": 1,
        "ca": 0,
        "thal": 3,
    },
    "Example 8": {
        "age": 62,
        "sex": 0,
        "cp": 0,
        "trestbps": 140,
        "chol": 268,
        "fbs": 0,
        "restecg": 0,
        "thalach": 160,
        "exang": 0,
        "oldpeak": 3.6,
        "slope": 0,
        "ca": 2,
        "thal": 2,
    },
    "Example 9": {
        "age": 59,
        "sex": 1,
        "cp": 3,
        "trestbps": 178,
        "chol": 270,
        "fbs": 0,
        "restecg": 0,
        "thalach": 145,
        "exang": 0,
        "oldpeak": 4.2,
        "slope": 0,
        "ca": 0,
        "thal": 3,
    },
}

example = st.selectbox(
    "Select Example Data",
    list(examples.keys())
)

selected_example = examples[example]

age = selected_example["age"]
sex = selected_example["sex"]
cp = selected_example["cp"]
trestbps = selected_example["trestbps"]
chol = selected_example["chol"]
fbs = selected_example["fbs"]
restecg = selected_example["restecg"]
thalach = selected_example["thalach"]
exang = selected_example["exang"]
oldpeak = selected_example["oldpeak"]
slope = selected_example["slope"]
ca = selected_example["ca"]
thal = selected_example["thal"]

age = st.number_input("Age", 1, 100, age)

sex = st.selectbox("Sex", [0,1], index=sex)

cp = st.selectbox("Chest Pain Type", [0,1,2,3], index=cp)

trestbps = st.number_input("Resting Blood Pressure", 80, 200, trestbps)

chol = st.number_input("Cholesterol", 100, 600, chol)

fbs = st.selectbox("Fasting Blood Sugar", [0,1], index=fbs)

restecg = st.selectbox("Rest ECG", [0,1,2], index=restecg)

thalach = st.number_input("Maximum Heart Rate", 60, 250, thalach)

exang = st.selectbox("Exercise Induced Angina", [0,1], index=exang)

oldpeak = st.number_input("Oldpeak", 0.0, 10.0, oldpeak)

slope = st.selectbox("Slope", [0,1,2], index=slope)

ca = st.selectbox("Number of Major Vessels", [0,1,2,3], index=ca)

thal = st.selectbox("Thal", [0,1,2,3], index=thal)

input_data = pd.DataFrame({
    'age':[age],
    'sex':[sex],
    'cp':[cp],
    'trestbps':[trestbps],
    'chol':[chol],
    'fbs':[fbs],
    'restecg':[restecg],
    'thalach':[thalach],
    'exang':[exang],
    'oldpeak':[oldpeak],
    'slope':[slope],
    'ca':[ca],
    'thal':[thal]
})

if st.button("Predict"):
    scaled_input_data = scaler.transform(input_data)

    lr_prediction = lr_model.predict(scaled_input_data)
    svm_prediction = svm_model.predict(scaled_input_data)
    knn_prediction = knn_model.predict(scaled_input_data)

    st.subheader("Predictions")

    if lr_prediction[0] == 1:
        st.error("Logistic Regression : Heart Disease Detected")
    else:
        st.success("Logistic Regression : No Heart Disease")

    if svm_prediction[0] == 1:
        st.error("SVM : Heart Disease Detected")
    else:
        st.success("SVM : No Heart Disease")

    if knn_prediction[0] == 1:
        st.error("KNN : Heart Disease Detected")
    else:
        st.success("KNN : No Heart Disease")