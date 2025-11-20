from prefect import task, flow
from sklearn.ensemble import RandomForestClassifier
from src.data_utils import load_data, clean_data, check_data_quality
from src.feature_utils import encode_features, split_data, scale_features
from src.model_utils import evaluate_model, log_model
import mlflow
import pandas as pd

# --- Tasks de préparation des données ---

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

# --- Task d'entraînement pour un set d'hyperparamètres ---

@task
def train_and_evaluate_task(X_train, X_test, y_train, y_test, params):
    model = RandomForestClassifier(**params, random_state=42)
    model.fit(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    # Log chaque modèle testé dans MLflow (optionnel)
    log_model(model, metrics, experiment_name="heart_attack_tuning")
    return model, metrics

# --- Flow principal avec recherche d'hyperparamètres et log du meilleur modèle ---

@flow(name="Heart Attack Model Tuning Pipeline")
def heart_attack_pipeline():
    df = ingest_task()
    X_train, X_test, y_train, y_test = prepare_task(df)

    param_grid = [
        {"n_estimators": 100, "max_depth": 5, "min_samples_split": 2},
        {"n_estimators": 200, "max_depth": 10, "min_samples_split": 4},
        {"n_estimators": 300, "max_depth": None, "min_samples_split": 2},
        {"n_estimators": 150, "max_depth": 8, "min_samples_split": 5},
    ]

    best_score = 0
    best_params = None
    best_metrics = None
    best_model = None

    for params in param_grid:
        print(f" Testing parameters: {params}")
        model, metrics = train_and_evaluate_task(X_train, X_test, y_train, y_test, params)
        roc_auc = metrics["roc_auc"]
        print(f" ROC AUC: {roc_auc:.4f}")

        if roc_auc > best_score:
            best_score = roc_auc
            best_params = params
            best_metrics = metrics
            best_model = model

    print("\n Best configuration found:")
    print(f"Parameters: {best_params}")
    print(f"Metrics: {best_metrics}")
    print(f"Best ROC AUC: {best_score:.4f}")

    # --- Log du meilleur modèle dans MLflow avec input_example ---
    mlflow.set_experiment("heart_attack_best_model")
    with mlflow.start_run():
        mlflow.log_params(best_params)
        mlflow.log_metrics(best_metrics)
        # Création d'un input_example pour que FastAPI puisse le charger correctement
        input_example = pd.DataFrame([X_train.iloc[0]]).iloc[0:1]
        mlflow.sklearn.log_model(
            best_model,
            name="model",
            input_example=input_example
        )
    print(" Meilleur modèle logué dans MLflow avec input_example.")

    return best_params, best_metrics
