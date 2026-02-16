
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware


model= joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

app = FastAPI(tittle="Student Pass/Fail Prediction API", description="API to predict if a student will pass or fail based on various features.",version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow all origins (OK for local dev)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class StudentInput(BaseModel):
    hours: float
    prev: float
    extra: str
    sleep: float
    papers: int

    def validate_inputs(hours, prev, sleep, papers):
        if not (0 <= hours <= 24):
            raise ValueError("Hours Studied must be between 0 and 24.")

        if not (0 <=prev <= 100):
            raise ValueError("Previous Scores must be between 0 and 100.")

        if not (0 <= sleep <= 24):
            raise ValueError("Sleep Hours must be between 0 and 24.")

        if papers < 0:
            raise ValueError("Sample Question Papers Practiced cannot be negative.")
        
@app.post("/predict")
def predict_student(student: StudentInput):
    
        # Validate inputs
        StudentInput.validate_inputs(student.hours, student.prev, student.sleep, student.papers)

        # Encode extracurricular
        extra = 1 if student.extra.lower() == "yes" else 0

        # Create input DataFrame
        input_df = pd.DataFrame([{
            "Hours Studied": student.hours,
            "Previous Scores": student.prev,
            "Extracurricular Activities": extra,
            "Sleep Hours": student.sleep,
            "Sample Question Papers Practiced": student.papers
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

        return {"result": label, "probability": round(prob * 100, 2)}
