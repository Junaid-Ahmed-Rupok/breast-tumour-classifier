import pandas as pd
import numpy as np
import joblib
import easygui
from sklearn.preprocessing import OrdinalEncoder

model = joblib.load('model.pkl')
features = joblib.load('features.pkl')


def input_dict():
    data = {}
    for feature in features:
         value = easygui.enterbox(f"Enter {feature}=")
         data[feature] = float(value) if value else 0.03
            
    return data

def predictor(user_dict):
    df = pd.DataFrame([user_dict])
    df = df[features]
    predictions = model.predict(df)
    return 'M' if predictions[0] == 1 else 'B'

p = predictor(input_dict())
easygui.msgbox(f"The predicted rating of the phone for the the given input is {p}")
