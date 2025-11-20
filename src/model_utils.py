from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import mlflow
import mlflow.sklearn

def train_model(X_train, y_train):
    """Entraîner un modèle"""
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Évaluer le modèle"""
    preds = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "f1_score": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, preds)
    }
    return metrics

def log_model(model, metrics, experiment_name="heart_attack"):
    """Logger le modèle et métriques dans MLflow"""
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run():
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model")
