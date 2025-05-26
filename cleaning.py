import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder
import joblib

def preprocessing(read_csv):
    df = pd.read_csv(read_csv)
    
    # dropping the unnecessary columns
    if 'Unnamed: 32' in df.columns:
        df = df.drop(columns=['Unnamed: 32'])
    
    # dealing with null values
    for cols in df.columns:
        if df[cols].isna().sum() > 0.8 * df.shape[0]:
            df = df.drop(columns=cols)
    
    
    if df.isna().sum().sum() > 0:
        df = df.apply(
            lambda cols: cols.fillna(cols.mean()) if np.issubdtype(cols.dtype, np.number)
            else cols.fillna(cols.mode()[0])
        )
    
    # dealing with duplicates 
    if df.duplicated().sum():
        df = df.drop_duplicates()
    
    # dealing with categorical label
    df.diagnosis = df.diagnosis.apply(lambda x: 1 if x == 'M' else 0)
    
    return df

cleaned_dataframe = preprocessing(r"C:\Users\JUNAID AHMED\Downloads\datasets\breast_cancer.csv")
joblib.dump(cleaned_dataframe, 'cleaned dataframe.pkl')