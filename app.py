import streamlit as st
import pandas as pd
import joblib

@st.cache_resource
def load_model(path):
    return joblib.load(path)

model = load_model("model/titanic_model.joblib")

embarked_map = {
    "C": "Cherbourg",
    "Q": "Queenstown",
    "S": "Southampton"
}

result_map = {
    0: "Not Survived",
    1: "Survived"
}

st.title("Demo Model Titanic")
st.caption("This is a demo model for predicting survival on the Titanic dataset.")

pclass = st.number_input("Pclass", 1, 3)
gender = st.radio("Gender", ["male", "female"])
age = st.number_input("Age", 0, 100)
sibsp = st.number_input("SibSp", 0, 10)
parch = st.number_input("Parch", 0, 10)
fare = st.number_input("Fare", 0, 550)
embarked = st.radio("Embarked", options=embarked_map.keys(), format_func=embarked_map.get)

button = st.button("Predict")

if button:
    data = pd.DataFrame({
        "Pclass" : [pclass],
        "Sex" : [gender],
        "Age" : [age],
        "SibSp" : [sibsp],
        "Parch" : [parch],
        "Fare" : [fare],
        "Embarked" : [embarked]
    })

    pred = model.predict(data)
    result = pred[0]

    if result == 0:
        st.error(f"Hasil Presdiksi: {result_map.get(result)}")
    else:
        st.success(f"Hasil Presdiksi: {result_map.get(result)}")
