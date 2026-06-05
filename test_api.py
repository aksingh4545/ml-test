"""
Test script to demonstrate how to use the Heart Disease Prediction API

HOW TO USE:
1. Start the server: python app.py
2. Run this script: python test_api.py
"""
import requests
import json
import time

API_URL = "http://127.0.0.1:5000"

# Wait for server to start
print("Waiting for server to start...")
server_ready = False
for i in range(10):
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        if response.status_code == 200:
            print("Server is ready!")
            server_ready = True
            break
    except:
        time.sleep(1)

if not server_ready:
    print("Server did not start in time. Please run: python app.py")
    exit()

# Example 1: Check API health
print("="*50)
print("1. Health Check")
print("="*50)
response = requests.get(f"{API_URL}/health")
print(json.dumps(response.json(), indent=2))

# Example 2: Get API documentation
print("\n" + "="*50)
print("2. API Documentation")
print("="*50)
response = requests.get(f"{API_URL}/")
print(json.dumps(response.json(), indent=2))

# Example 3: Predict heart disease (Patient with heart disease)
print("\n" + "="*50)
print("3. Prediction - Patient with Heart Disease")
print("="*50)
patient_data_1 = {
    "Age": 60,
    "Sex": 1,
    "Chest pain type": 4,
    "BP": 140,
    "Cholesterol": 293,
    "FBS over 120": 0,
    "EKG results": 2,
    "Max HR": 170,
    "Exercise angina": 0,
    "ST depression": 1.2,
    "Slope of ST": 2,
    "Number of vessels fluro": 2,
    "Thallium": 7
}

response = requests.post(f"{API_URL}/predict", json=patient_data_1)
print(json.dumps(response.json(), indent=2))

# Example 4: Predict heart disease (Healthy patient)
print("\n" + "="*50)
print("4. Prediction - Healthy Patient")
print("="*50)
patient_data_2 = {
    "Age": 44,
    "Sex": 1,
    "Chest pain type": 3,
    "BP": 140,
    "Cholesterol": 235,
    "FBS over 120": 0,
    "EKG results": 2,
    "Max HR": 180,
    "Exercise angina": 0,
    "ST depression": 0,
    "Slope of ST": 1,
    "Number of vessels fluro": 0,
    "Thallium": 3
}

response = requests.post(f"{API_URL}/predict", json=patient_data_2)
print(json.dumps(response.json(), indent=2))

# Example 5: Test with missing fields (error handling)
print("\n" + "="*50)
print("5. Error Handling - Missing Fields")
print("="*50)
incomplete_data = {
    "Age": 60,
    "Sex": 1
}
response = requests.post(f"{API_URL}/predict", json=incomplete_data)
print(json.dumps(response.json(), indent=2))

print("\n" + "="*50)
print("All tests completed!")
print("="*50)
