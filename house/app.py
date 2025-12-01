from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load Model
model = joblib.load("house_price_model.pkl")

@app.route("/")  
def home():
    return render_template("index.html")  # your HTML file

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()  # Get JSON data from fetch()

    size = data["size"]
    bedrooms = data["bedrooms"]
    age = data["age"]

    # Convert to array for model
    features = np.array([[size, bedrooms, age]])
    result = model.predict(features)[0]

    return jsonify({"predicted_price": float(result)})

if __name__ == "__main__":
    app.run(debug=True)
