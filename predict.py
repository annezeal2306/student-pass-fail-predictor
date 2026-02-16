# ===============================
# CLI App: Student Pass Prediction
# ===============================

import argparse
import pandas as pd
import joblib


# Load trained model & scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

def validate_inputs(hours, prev, sleep, papers):
    if not (0 <= hours <= 24):
        raise ValueError("Hours Studied must be between 0 and 24.")

    if not (0 <= prev <= 100):
        raise ValueError("Previous Scores must be between 0 and 100.")

    if not (0 <= sleep <= 24):
        raise ValueError("Sleep Hours must be between 0 and 24.")

    if papers < 0:
        raise ValueError("Sample Question Papers Practiced cannot be negative.")


def predict_student(hours, prev, extra, sleep, papers):

    # 🔒 Validate inputs
    validate_inputs(hours, prev, sleep, papers)
    

    # Encode extracurricular
    extra = 1 if extra.lower() == "yes" else 0

    # Create input DataFrame
    input_df = pd.DataFrame([{
        "Hours Studied": hours,
        "Previous Scores": prev,
        "Extracurricular Activities": extra,
        "Sleep Hours": sleep,
        "Sample Question Papers Practiced": papers
    }])

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Predict probability
    prob = model.predict_proba(input_scaled)[0][1]

    if prob >= 0.85:
        label = "PASS ✅ (High Confidence)"
    elif prob >= 0.6:
        label = "PASS ⚠️ (Medium Confidence)"
    else:
        label = "FAIL ❌ (At Risk)"

    return label, prob


# -------------------------------
# CLI Arguments
# -------------------------------
parser = argparse.ArgumentParser(description="Student Pass/Fail Prediction CLI")

parser.add_argument("--hours", type=float, required=True, help="Hours studied")
parser.add_argument("--prev", type=float, required=True, help="Previous score")
parser.add_argument("--extra", type=str, required=True, choices=["yes", "no"], help="Extracurricular activities (yes/no)")
parser.add_argument("--sleep", type=float, required=True, help="Sleep hours")
parser.add_argument("--papers", type=int, required=True, help="Sample papers practiced")

args = parser.parse_args()

try:
    result, probability = predict_student(
        args.hours,
        args.prev,
        args.extra,
        args.sleep,
        args.papers
    )

    print("\nPrediction Result")
    print("-----------------")
    print("Result:", result)
    print("Probability of Passing:", round(probability * 100, 2), "%")

except ValueError as e:
    print("\n❌ Input Error:", e)
