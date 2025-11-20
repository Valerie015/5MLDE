from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd

def encode_features(df):
    """Encoder les variables catégoriques si nécessaire"""
    df_encoded = pd.get_dummies(df, drop_first=True)
    return df_encoded

def scale_features(X_train, X_test):
    """Standardisation des features"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled

def split_data(df, target="target"):
    """Séparer train/test"""
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=0.2, random_state=42)
