from fastapi import FastAPI, HTTPException
import mlflow.sklearn
import pandas as pd
import uvicorn
import glob

app = FastAPI()

# Cherche tous les modèles MLflow dans tous les experiment_id et model_name
runs = sorted(glob.glob("mlruns/*/models/*/artifacts"), reverse=True)

if not runs:
    print(" Aucun modèle trouvé dans mlruns/. Lance d'abord le pipeline d'entraînement.")
    model = None
else:
    MLFLOW_MODEL_PATH = runs[0]
    print(f" Modèle chargé depuis : {MLFLOW_MODEL_PATH}")
    model = mlflow.sklearn.load_model(MLFLOW_MODEL_PATH)

# Seuil de prédiction (modifiable pour tests)
THRESHOLD = 0.35

# --- Endpoint de prédiction ---
@app.post("/predict")
def predict(data: dict):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Aucun modèle disponible. Veuillez entraîner le modèle d'abord."
        )

    # Convertir le JSON en DataFrame
    df = pd.DataFrame([data])

    # Probabilité de la classe 1
    prob_class1 = model.predict_proba(df)[0][1]

    # Prédiction selon le seuil
    pred_class = 1 if prob_class1 >= THRESHOLD else 0

    return {
        "prediction": int(pred_class)
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
