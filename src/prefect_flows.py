from prefect import task, flow
from src.data_utils import load_data, clean_data, check_data_quality
from src.feature_utils import encode_features, split_data, scale_features
from src.model_utils import train_model, evaluate_model, log_model

@task
def ingest_task():
    df = load_data()
    check_data_quality(df)
    return clean_data(df)

@task
def prepare_task(df):
    df_encoded = encode_features(df)
    X_train, X_test, y_train, y_test = split_data(df_encoded)
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test

@task
def train_task(X_train, y_train):
    return train_model(X_train, y_train)

@task
def evaluate_task(model, X_test, y_test):
    metrics = evaluate_model(model, X_test, y_test)
    log_model(model, metrics)
    return metrics

@flow
def heart_attack_pipeline():
    df = ingest_task()
    X_train, X_test, y_train, y_test = prepare_task(df)
    model = train_task(X_train, y_train)
    metrics = evaluate_task(model, X_test, y_test)
    print("Metrics:", metrics)