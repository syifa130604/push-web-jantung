
import os
import json
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# Memuat bobot ANN dan konfigurasi fitur
weights = np.load(
    os.path.join(MODEL_DIR, "ann_deploy_weights.npz")
)

with open(
    os.path.join(MODEL_DIR, "deploy_config.json"),
    "r",
    encoding="utf-8"
) as f:
    config = json.load(f)

feature_cols = config["feature_columns"]

# Nilai default dari heart.csv
DEFAULT_VALUES = {
    "age": 55.0,
    "gender": "Male",
    "region": "Urban",
    "income_level": "Middle",
    "hypertension": 0,
    "diabetes": 0,
    "cholesterol_level": 199.0,
    "obesity": 0,
    "waist_circumference": 93.0,
    "family_history": 0,
    "smoking_status": "Never",
    "alcohol_consumption": "None",
    "physical_activity": "Low",
    "dietary_habits": "Unhealthy",
    "air_pollution_exposure": "Moderate",
    "stress_level": "Moderate",
    "sleep_hours": 6.51,
    "blood_pressure_systolic": 130.0,
    "blood_pressure_diastolic": 80.0,
    "fasting_blood_sugar": 109.0,
    "cholesterol_hdl": 49.0,
    "cholesterol_ldl": 130.0,
    "triglycerides": 149.0,
    "EKG_results": "Normal",
    "previous_heart_disease": 0,
    "medication_usage": 0,
    "participated_in_free_screening": 1
}


def prepare_input(form_data):
    row = DEFAULT_VALUES.copy()

    numeric_fields = [
        "age",
        "hypertension",
        "diabetes",
        "obesity",
        "previous_heart_disease",
        "cholesterol_level",
        "fasting_blood_sugar"
    ]

    for field in numeric_fields:
        if field in form_data:
            row[field] = float(form_data[field])

    # Encoding fitur sesuai feature_columns asli
    encoded = []

    for feature in feature_cols:
        if feature in row:
            encoded.append(float(row[feature]))
        else:
            matched = False

            for column, value in row.items():
                prefix = column + "_"

                if feature.startswith(prefix):
                    category = feature[len(prefix):]
                    encoded.append(
                        1.0 if str(value) == category else 0.0
                    )
                    matched = True
                    break

            if not matched:
                encoded.append(0.0)

    return np.array([encoded], dtype=np.float64)


def predict_heart_attack(form_data):
    x = prepare_input(form_data)

    # StandardScaler
    x = (x - weights["mean"]) / weights["scale"]

    # Dense 64, ReLU
    x = x @ weights["W0"] + weights["b0"]
    x = np.maximum(x, 0)

    # Dense 32, ReLU
    x = x @ weights["W1"] + weights["b1"]
    x = np.maximum(x, 0)

    # Dense 16, ReLU
    x = x @ weights["W2"] + weights["b2"]
    x = np.maximum(x, 0)

    # Dense 1, Sigmoid
    x = x @ weights["W3"] + weights["b3"]
    x = 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    prob = float(x[0][0])
    pred_class = int(prob > 0.5)

    return pred_class, round(prob * 100, 2)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    inputs = {
        "age": 55,
        "previous_heart_disease": 0,
        "hypertension": 0,
        "diabetes": 0,
        "obesity": 0,
        "cholesterol_level": 199,
        "fasting_blood_sugar": 109
    }

    if request.method == "POST":
        try:
            inputs = {
                "age": int(request.form["age"]),
                "previous_heart_disease": int(
                    request.form["previous_heart_disease"]
                ),
                "hypertension": int(
                    request.form["hypertension"]
                ),
                "diabetes": int(request.form["diabetes"]),
                "obesity": int(request.form["obesity"]),
                "cholesterol_level": int(
                    request.form["cholesterol_level"]
                ),
                "fasting_blood_sugar": int(
                    request.form["fasting_blood_sugar"]
                )
            }

            pred_class, prob_pct = predict_heart_attack(inputs)
            prob_0 = round(100.0 - prob_pct, 2)

            result = {
                "pred_class": pred_class,
                "prob_pct": prob_pct,
                "prob_0": prob_0,
                "label": (
                    "Berisiko (1)"
                    if pred_class == 1
                    else "Tidak Berisiko (0)"
                ),
                "chart_metrics": {
                    "age": inputs["age"],
                    "cholesterol": inputs["cholesterol_level"],
                    "glucose": inputs["fasting_blood_sugar"],
                    "ref_age": 55,
                    "ref_cholesterol": 199,
                    "ref_glucose": 109
                }
            }

        except (ValueError, KeyError):
            return "Input tidak valid. Periksa kembali data yang dimasukkan.", 400

    return render_template(
        "index.html",
        result=result,
        inputs=inputs
    )


if __name__ == "__main__":
    app.run(debug=False)
