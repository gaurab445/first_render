from flask import Flask, request, jsonify
import numpy as np
import pickle

app = Flask(__name__)

# Load model and scaler
with open('model.diabetes.pkl', 'rb') as f:
    model = pickle.load(f)

# If you saved scaler separately:
try:
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except FileNotFoundError:
    scaler = None
    print("Warning: scaler.pkl not found. Make sure you standardize inputs the same way as training.")

@app.route('/')
def index():
    return "Diabetes model API. POST JSON to /predict"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'features' not in data:
        return jsonify({'error': 'JSON with key "features" required. Example: {\"features\": [1,157,72,21,168,25.6,0.123,24] }'}), 400

    features = data['features']
    try:
        arr = np.array(features).reshape(1, -1).astype(float)
    except Exception as e:
        return jsonify({'error': 'Could not parse features: ' + str(e)}), 400

    if scaler is not None:
        try:
            arr = scaler.transform(arr)
        except Exception as e:
            return jsonify({'error': 'Scaler transform error: ' + str(e)}), 500

    try:
        pred = model.predict(arr)
    except Exception as e:
        return jsonify({'error': 'Model prediction error: ' + str(e)}), 500

    # Return numeric prediction and optional text
    return jsonify({'prediction': int(pred[0])})

if __name__ == '__main__':
    app.run(debug=True)
