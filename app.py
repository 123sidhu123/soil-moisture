from flask import Flask, render_template, request
import pickle
import os

app = Flask(__name__)

# Load trained ML model
model_path = os.path.join(os.path.dirname(__file__), "rf_model.pkl")
model = pickle.load(open(model_path, "rb"))

# Home page (form page)
@app.route("/")
def home():
    return render_template("index.html")

# When user clicks Predict
@app.route("/predict", methods=["POST"])
def predict():

    R = float(request.form["R"])
    EC = float(request.form["EC"])
    T = float(request.form["Temp"])
    pH = float(request.form["pH"])

    # Feature engineering (same as training)
    X1 = 1/R
    X2 = EC / (1 + 0.02*(T-25))
    X3 = T - 25
    X4 = 7 - pH

    moisture = model.predict([[X1,X2,X3,X4]])

    return render_template("index.html",
                           prediction=round(moisture[0],2))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
