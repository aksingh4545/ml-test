from flask import Flask, request, jsonify
import joblib
import numpy as np
import os
import pandas as pd

app = Flask(__name__)

# Load model and scaler
print("Loading model and scaler...")
model = joblib.load('models/best_model_Logistic_Regression.pkl')
scaler = joblib.load('models/scaler.pkl')
print("Model and scaler loaded successfully!")

@app.route('/', methods=['GET'])
def home():
    """API Documentation"""
    return jsonify({
        'message': 'Heart Disease Prediction API',
        'endpoints': {
            'GET /': 'API documentation',
            'POST /predict': 'Predict heart disease (send JSON with patient data)',
            'GET /health': 'Check API status'
        },
        'required_fields': [
            'Age', 'Sex', 'Chest pain type', 'BP', 'Cholesterol',
            'FBS over 120', 'EKG results', 'Max HR', 'Exercise angina',
            'ST depression', 'Slope of ST', 'Number of vessels fluro', 'Thallium'
        ]
    })

@app.route('/health', methods=['GET'])
def health():
    """Health check"""
    return jsonify({'status': 'healthy', 'model_loaded': True})

@app.route('/predict', methods=['POST'])
def predict():
    """Predict heart disease based on patient data"""
    try:
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Define required fields
        required_fields = [
            'Age', 'Sex', 'Chest pain type', 'BP', 'Cholesterol',
            'FBS over 120', 'EKG results', 'Max HR', 'Exercise angina',
            'ST depression', 'Slope of ST', 'Number of vessels fluro', 'Thallium'
        ]
        
        # Validate input
        missing = [field for field in required_fields if field not in data]
        if missing:
            return jsonify({
                'error': f'Missing fields: {", ".join(missing)}'
            }), 400
        
        # Create DataFrame from input
        input_data = pd.DataFrame([[data[field] for field in required_fields]], 
                                  columns=required_fields)
        
        # Scale features
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        # Format response
        result = {
            'prediction': 'Presence' if prediction == 1 else 'Absence',
            'confidence': {
                'Presence': f'{probability[1]*100:.2f}%',
                'Absence': f'{probability[0]*100:.2f}%'
            },
            'risk_level': 'High' if prediction == 1 else 'Low'
        }
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Heart Disease Prediction API...")
    port = int(os.environ.get("PORT", "5000"))
    print(f"API running at: http://0.0.0.0:{port}")
    print(f"Docs at: http://0.0.0.0:{port}/")
    app.run(host='0.0.0.0', port=port, debug=False)
