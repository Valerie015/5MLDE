import pandas as pd

def load_data(path="data/heart_attack.csv"):
    return pd.read_csv(path)

def check_data_quality(df):
    print("Types de colonnes :\n", df.dtypes)
    print("Valeurs manquantes :\n", df.isnull().sum())

def clean_data(df):
    for col in df.select_dtypes(include="number").columns:
        df[col].fillna(df[col].mean(), inplace=True)
    return df
