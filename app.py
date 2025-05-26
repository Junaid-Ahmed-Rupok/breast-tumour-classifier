import pandas as pd
import streamlit as st
import joblib

# loading necessary components
model = joblib.load('model.pkl')
features = joblib.load('features.pkl')

# titling the app
st.title('Breast Cancer Prediction')

# input dictionary
def input_dict():
    data = {}
    for feature in features:
        value = st.number_input(f"Enter {feature}=", value=0.0)
        data[feature] = float(value) 
    
    return data

# Get user input
user_input = input_dict()

if st.button('Predict'):
    df = pd.DataFrame([user_input])
    df = df[features]
    prediction = model.predict(df)
    p = 'M' if prediction[0] == 1 else 'B'
    
    st.success(f"The prediction of the given input is {p}")    