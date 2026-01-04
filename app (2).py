from flask import Flask, request, jsonify
import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import os

# Initialize Flask
app = Flask(__name__)

# Path for saved model
MODEL_FILE = "knn_breast_model.pkl"
SCALER_FILE = "scaler_breast.pkl"

# Train and save model if not exists
if not os.path.exists(MODEL_FILE) or not os.path.exists(SCALER_FILE):
    # Load dataset
    data = load_breast_cancer()
    X = data.data
    y = data.target

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # Train KNN
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)

    # Save model and scaler
    joblib.dump(knn, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)

# Load dataset info for class names
data = load_breast_cancer()

@app.route('/')
def home():
    return "KNN Breast Cancer Model (PKL) is Running!"

@app.route('/predict', methods=['POST'])
def predict():
    features = np.array(request.json['features']).reshape(1, -1)

    # Load model and scaler
    knn = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)

    # Scale features
    features_scaled = scaler.transform(features)
    prediction = knn.predict(features_scaled)[0]

    return jsonify({
        "prediction": int(prediction),
        "class_name": data.target_names[prediction]
    })

if __name__ == "__main__":
    app.run(debug=True)
