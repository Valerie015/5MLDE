import requests

# URL de ton API
url = "http://localhost:8000/predict"

# Liste de patients à tester
patients = [
    {
        "age": 63,
        "sex": 1,
        "cp": 3,
        "trestbps": 145,
        "chol": 233,
        "fbs": 1,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 2.3,
        "slope": 0,
        "ca": 0,
        "thal": 1
    },
    {
        "age": 20,
        "sex": 0,
        "cp": 2,
        "trestbps": 120,
        "chol": 240,
        "fbs": 0,
        "restecg": 1,
        "thalach": 160,
        "exang": 1,
        "oldpeak": 1.2,
        "slope": 2,
        "ca": 1,
        "thal": 2
    }

]

# Boucle sur tous les patients et envoie la requête POST
for i, patient in enumerate(patients, start=1):
    response = requests.post(url, json=patient)
    if response.status_code == 200:
        result = response.json()
        prediction = result['prediction']
        print(f"Patient {i} → prédiction : {prediction}")
    else:
        print(f"Patient {i} → erreur : {response.status_code}, {response.json()}")