# ============================================================
# Week 4 — FastAPI Serving
# Run: uvicorn api.main:app --reload --port 8000
# Docs: http://localhost:8000/docs
# ============================================================

import os, sys, pickle, io
import numpy as np
import pandas as pd
from enum import Enum
from typing import List, Optional
from datetime import datetime
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# ── Add project root to path so 'features' module is found ─
PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

MODEL_PATH    = os.path.join(PROJECT_ROOT, "models", "saved", "best_model.pkl")
PIPELINE_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "feature_pipeline.pkl")

app = FastAPI(
    title="Crop Yield Predictor API",
    description="Predicts crop yield (kg/hectare) across Indian states using LightGBM.",
    version="1.0.0",
)

model = None; pipeline_objects = None; model_loaded_at = None

@app.on_event("startup")
def load_artifacts():
    global model, pipeline_objects, model_loaded_at
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(PIPELINE_PATH, "rb") as f:
            pipeline_objects = pickle.load(f)
        model_loaded_at = datetime.utcnow().isoformat()
        print(f"Model loaded    : {MODEL_PATH}")
        print(f"Pipeline loaded : {PIPELINE_PATH}")
    except FileNotFoundError as e:
        print(f"WARNING: {e}\nRun: python -m models.train")

# ── Enums ─────────────────────────────────────────────────
class Season(str, Enum):
    kharif="Kharif"; rabi="Rabi"; zaid="Zaid"
    whole_year="Whole Year"; summer="Summer"
    winter="Winter"; autumn="Autumn"

STATE_RAIN = {
    "Punjab":649,"Haryana":614,"Uttar Pradesh":899,"Madhya Pradesh":1017,
    "Maharashtra":1177,"Karnataka":1248,"Tamil Nadu":998,"Andhra Pradesh":975,
    "Kerala":3055,"West Bengal":1582,"Gujarat":832,"Rajasthan":531,
    "Bihar":1186,"Odisha":1489,"Assam":2818,
}

# ── Schemas ───────────────────────────────────────────────
class PredictRequest(BaseModel):
    state              : str             = Field(..., example="Punjab")
    crop               : str             = Field(..., example="Wheat")
    season             : Season          = Field(..., example="Rabi")
    area_hectares      : float           = Field(..., gt=0, example=500.0)
    crop_year          : int             = Field(..., ge=1997, le=2030, example=2024)
    annual_rainfall_mm : Optional[float] = Field(None, example=680.0)

class PredictResponse(BaseModel):
    predicted_yield_kg_per_hectare : float
    predicted_production_tonnes    : float
    confidence                     : str
    model_version                  : str = "LightGBM_v1"
    note                           : str

class ModelInfoResponse(BaseModel):
    model_name : str; version : str
    loaded_at  : Optional[str]; status : str; features : List[str]

# ── Helpers ───────────────────────────────────────────────
def build_row(req):
    return pd.DataFrame([{
        "State_Name":"State_Name","Crop":req.crop,"Season":req.season.value,
        "Area":req.area_hectares,"Production":0,"Crop_Year":req.crop_year,
        "Annual_Rainfall": req.annual_rainfall_mm or STATE_RAIN.get(req.state, 900),
        "State_Name": req.state,
    }])

def run_predict(df):
    from features.feature_pipeline import transform_new
    return np.expm1(model.predict(transform_new(df, pipeline_objects)))

def confidence(y):
    return "Low" if y<500 else "Medium" if y>50000 else "High"

# ── Routes ────────────────────────────────────────────────
@app.get("/")
def root(): return {"message":"Crop Yield Predictor API. Visit /docs"}

@app.get("/health")
def health(): return {"status":"ok" if model else "model_not_loaded"}

@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    if not model: raise HTTPException(503,"Model not loaded.")
    return ModelInfoResponse(model_name="LightGBM",version="1.0.0",
        loaded_at=model_loaded_at,status="loaded",
        features=pipeline_objects.get("feature_cols",[]))

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not model: raise HTTPException(503,"Model not loaded. Run train first.")
    try:
        pred = run_predict(build_row(req))[0]
        return PredictResponse(
            predicted_yield_kg_per_hectare=round(float(pred),2),
            predicted_production_tonnes=round(float(pred*req.area_hectares/1000),2),
            confidence=confidence(pred),
            note=f"{req.crop} in {req.state} ({req.season.value} {req.crop_year})")
    except Exception as e:
        raise HTTPException(400, str(e))

@app.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    if not model: raise HTTPException(503,"Model not loaded.")
    df = pd.read_csv(io.BytesIO(await file.read()))
    df_p = df.rename(columns={"state":"State_Name","crop":"Crop","season":"Season",
        "area_hectares":"Area","crop_year":"Crop_Year","annual_rainfall_mm":"Annual_Rainfall"})
    if "Annual_Rainfall" not in df_p.columns: df_p["Annual_Rainfall"]=900
    df_p["Production"]=0
    preds = run_predict(df_p)
    df["predicted_yield_kg_per_hectare"] = np.round(preds,2)
    df["predicted_production_tonnes"]    = np.round(preds*df["area_hectares"]/1000,2)
    out=io.StringIO(); df.to_csv(out,index=False); out.seek(0)
    return StreamingResponse(iter([out.getvalue()]),media_type="text/csv",
        headers={"Content-Disposition":"attachment; filename=predictions.csv"})

@app.get("/states")
def states(): return {"states": list(STATE_RAIN.keys())}

@app.get("/crops/top")
def crops(): return {"crops":["Rice","Wheat","Maize","Sugarcane","Cotton",
    "Groundnut","Soyabean","Jowar","Bajra","Mustard","Potato","Onion"]}
