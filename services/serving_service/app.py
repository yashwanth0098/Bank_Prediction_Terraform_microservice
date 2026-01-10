from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import List
import pandas as pd
import os

from services.serving_service.model_loader import load_model


# =====================================================
# APP CONFIG
# =====================================================
app = FastAPI(
    title="Bank Term Deposit Prediction API",
    version="1.0.0",
)

# Load model once at startup (MLflow Registry)
model = load_model()

# Threshold used only internally
PREDICTION_THRESHOLD = 0.5


# =====================================================
# OUTPUT CONFIG
# =====================================================
PREDICTIONS_DIR = "predictions"
os.makedirs(PREDICTIONS_DIR, exist_ok=True)


# =====================================================
# MODEL INPUT SCHEMA (SOURCE OF TRUTH)
# =====================================================
FEATURE_COLUMNS = [
    "age",
    "job",
    "marital",
    "education",
    "default_status",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "emp_var_rate",
    "cons_price_idx",
    "cons_conf_idx",
    "euribor3m",
    "nr_employed",
]


# =====================================================
# REQUEST / RESPONSE SCHEMAS
# =====================================================
class PredictionRequest(BaseModel):
    features: List


class PredictionResponse(BaseModel):
    y: str  # "yes" or "no"


# =====================================================
# HEALTH & ROOT
# =====================================================
@app.get("/")
def root():
    return {
        "service": "Bank Term Deposit Prediction API",
        "status": "running",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


# =====================================================
# UTILITY: ENFORCE SCHEMA
# =====================================================
def enforce_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensures dataframe:
    - Has all required columns
    - Has correct column order
    - Fills missing columns with safe defaults
    """
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0

    return df[FEATURE_COLUMNS]


# =====================================================
# SINGLE RECORD PREDICTION
# =====================================================
@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    try:
        if len(request.features) != len(FEATURE_COLUMNS):
            raise HTTPException(
                status_code=400,
                detail=f"Expected {len(FEATURE_COLUMNS)} features, "
                       f"received {len(request.features)}",
            )

        df = pd.DataFrame([request.features], columns=FEATURE_COLUMNS)
        df = enforce_schema(df)

        probability = model.predict_proba(df)[0][1]
        y = "yes" if probability >= PREDICTION_THRESHOLD else "no"

        return PredictionResponse(y=y)

    except Exception as e:
        print("SINGLE PREDICTION ERROR:", e)
        raise HTTPException(status_code=500, detail=str(e))


# =====================================================
# BATCH CSV PREDICTION
# =====================================================
@app.post("/predict-file")
async def predict_file(file: UploadFile = File(...)):
    try:
        if not file.filename.lower().endswith(".csv"):
            raise HTTPException(
                status_code=400,
                detail="Only CSV files are supported",
            )

        df = pd.read_csv(file.file)

        # Remove target column if accidentally included
        if "y" in df.columns:
            df.drop(columns=["y"], inplace=True)

        df = enforce_schema(df)

        probabilities = model.predict_proba(df)[:, 1]
        df["y"] = ["yes" if p >= PREDICTION_THRESHOLD else "no" for p in probabilities]

        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(
            PREDICTIONS_DIR,
            f"predictions_{timestamp}.csv",
        )

        df.to_csv(output_path, index=False)

        return {
            "rows": len(df),
            "predictions_file": output_path,
            "preview": df.head(10).to_dict(orient="records"),
        }

    except Exception as e:
        print("FILE PREDICTION ERROR:", e)
        raise HTTPException(status_code=500, detail=str(e))
