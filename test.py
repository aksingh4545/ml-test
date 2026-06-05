import requests

patient = {
    "Age": 60, "Sex": 1, "Chest pain type": 4, "BP": 140, "Cholesterol": 293,
    "FBS over 120": 0, "EKG results": 2, "Max HR": 170, "Exercise angina": 0,
    "ST depression": 1.2, "Slope of ST": 2, "Number of vessels fluro": 2, "Thallium": 7
}

resp = requests.post("http://127.0.0.1:5000/predict", json=patient)
print(resp.status_code, resp.json())