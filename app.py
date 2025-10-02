import pandas as pd
from flask import Flask, request, jsonify, render_template
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib, os

app = Flask(__name__)

DATA_PATH = "data/Health_insurance.csv"
MODEL_PATH = "models/model.pkl"

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/train", methods=["POST"])
def train():
    try:
        df = pd.read_csv(DATA_PATH)
        X = df.drop("charges", axis=1)
        y = df["charges"]

        # For categorical encoding
        X = pd.get_dummies(X, drop_first=True)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        os.makedirs("models", exist_ok=True)
        joblib.dump(model, MODEL_PATH)

        return jsonify({"message": "Model trained successfully", "train_size": len(X_train)})
    except Exception as e:
        return jsonify({"error": str(e)})

@app.route("/test", methods=["POST"])
def test():
    try:
        df = pd.read_csv(DATA_PATH)
        X = df.drop("charges", axis=1)
        y = df["charges"]

        X = pd.get_dummies(X, drop_first=True)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = joblib.load(MODEL_PATH)
        y_pred = model.predict(X_test)

        from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
        import numpy as np

        return jsonify({
            "r2_score": r2_score(y_test, y_pred),
            "mae": mean_absolute_error(y_test, y_pred),
            "mse": mean_squared_error(y_test, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred))
        })
    except Exception as e:
        return jsonify({"error": str(e)})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        df = pd.DataFrame([data])

        # Match training encoding
        full_df = pd.read_csv(DATA_PATH)
        X_full = pd.get_dummies(full_df.drop("charges", axis=1), drop_first=True)

        df = pd.get_dummies(df, drop_first=True)
        df = df.reindex(columns=X_full.columns, fill_value=0)

        model = joblib.load(MODEL_PATH)
        prediction = model.predict(df)[0]

        return jsonify({"prediction": float(prediction)})
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
