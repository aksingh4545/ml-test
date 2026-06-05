# Heart Disease Prediction API - Learning Guide

## Project Structure
```
ml-test/
├── data/
│   └── Heart_Disease_Prediction.csv   # Training data
├── models/
│   ├── best_model_Logistic_Regression.pkl  # Trained model
│   └── scaler.pkl                     # Feature scaler
├── app.py                             # Flask API server
├── train_model.py                     # Model training script
├── test_api.py                        # API test script
└── requirements.txt                   # Dependencies
```

## How It Works

### 1. The Model (`train_model.py`)
- Loads heart disease data
- Preprocesses features (scales them to same range)
- Trains 4 models: Logistic Regression, Random Forest, XGBoost, SVM
- Picks best model (Logistic Regression with 85% accuracy)
- Saves model + scaler as `.pkl` files

### 2. The API (`app.py`)
Flask creates a web server that exposes **endpoints** (URLs):

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | API documentation |
| `/health` | GET | Check if server is running |
| `/predict` | POST | Send patient data, get prediction |

**Key Flow:**
```
Client Request → Flask receives JSON → Validate → Scale → Predict → Return JSON
```

### 3. How `/predict` Works (Step by Step)

```python
# Step 1: Receive JSON from client
data = request.get_json()
# Example input: {"Age": 60, "Sex": 1, "BP": 140, ...}

# Step 2: Validate all required fields exist
missing = [field for field in required_fields if field not in data]

# Step 3: Convert to DataFrame (same format as training data)
input_data = pd.DataFrame([[data[field] for field in required_fields]])

# Step 4: Scale features (same scaling as training)
input_scaled = scaler.transform(input_data)

# Step 5: Make prediction
prediction = model.predict(input_scaled)[0]  # 0 or 1
probability = model.predict_proba(input_scaled)[0]  # confidence %

# Step 6: Return JSON response
return jsonify({
    'prediction': 'Presence' if prediction == 1 else 'Absence',
    'confidence': {...},
    'risk_level': 'High' if prediction == 1 else 'Low'
})
```

## How to Use

### Start the API Server
```bash
# Activate virtual environment
env\Scripts\activate

# Run the server
python app.py
```
Server runs at: `http://127.0.0.1:5000`

### Make API Calls

**Using Python (requests library):**
```python
import requests

patient = {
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

response = requests.post("http://127.0.0.1:5000/predict", json=patient)
print(response.json())
# Output: {'prediction': 'Presence', 'confidence': {...}, 'risk_level': 'High'}
```

**Using cURL (command line):**
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d "{\"Age\":60,\"Sex\":1,\"Chest pain type\":4,\"BP\":140,...}"
```

**Using JavaScript (fetch):**
```javascript
fetch('http://127.0.0.1:5000/predict', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(patientData)
})
.then(res => res.json())
.then(data => console.log(data));
```

## Key Concepts

### What is Flask?
Flask is a lightweight Python web framework. It lets you:
- Define URLs (routes) that respond to HTTP requests
- Receive data (JSON, forms, files)
- Return responses (JSON, HTML, files)

### What is an API?
API = **Application Programming Interface**
- A way for programs to talk to each other
- Client sends request → Server processes → Returns response
- Uses HTTP (same protocol as web browsers)

### HTTP Methods
- **GET** - Request data (like visiting a URL)
- **POST** - Send data (like submitting a form)
- **PUT** - Update data
- **DELETE** - Remove data

### JSON (JavaScript Object Notation)
Standard data format for API communication:
```json
{
    "key": "value",
    "number": 42,
    "nested": {"inner": "value"}
}
```

## Next Steps to Learn More

1. **Add more endpoints** - `/predict/batch` for multiple patients
2. **Add authentication** - Require API keys
3. **Add logging** - Track all predictions
4. **Deploy to cloud** - Use Heroku, AWS, or Render
5. **Build a frontend** - React/HTML page to submit predictions
6. **Use FastAPI** - Modern alternative to Flask

## Test It Now
```bash
# Terminal 1 - Start server
python app.py

# Terminal 2 - Run tests
python test_api.py
```
