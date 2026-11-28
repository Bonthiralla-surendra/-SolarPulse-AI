"""
Phase 11 Task 8: Production FastAPI Service
Provides enterprise REST API endpoints for external SCADA systems, live IoT telemetry,
and programmatic forecasting integration.
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.responses import JSONResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.config import (
    APP_NAME,
    APP_VERSION,
    verify_system_integrity,
    INPUT_FEATURES
)
from backend.models.prediction_service import get_prediction_service
from backend.data_processing.dashboard_service import (
    get_overall_kpis,
    get_plant_comparison_summary,
    get_diurnal_generation_trends,
    get_inverter_rankings,
    filter_solar_data
)

# Initialize FastAPI application
app = FastAPI(
    title=f"{APP_NAME} - REST API",
    version=APP_VERSION,
    description=(
        "Production RESTful API for Solar Inverter Power Prediction and Plant Analytics. "
        "Provides endpoints for real-time inference, facility KPIs, diurnal trends, and inverter health."
    )
)

# ==============================================================================
# PYDANTIC REQUEST / RESPONSE SCHEMAS
# ==============================================================================
class PredictionRequest(BaseModel):
    IRRADIATION: float = Field(..., ge=0.0, le=2.0, description="Plane-of-array solar irradiance (kW/m²)")
    EFFECTIVE_IRRADIANCE: float = Field(..., ge=0.0, le=2.0, description="Angle-adjusted optical irradiance (kW/m²)")
    MODULE_TEMPERATURE: float = Field(..., ge=-10.0, le=90.0, description="PV backplate temperature (°C)")
    AMBIENT_TEMPERATURE: float = Field(..., ge=-10.0, le=60.0, description="Ambient air temperature (°C)")
    TEMP_DIFF: float = Field(..., description="Thermal gradient (MODULE_TEMP - AMBIENT_TEMP)")
    IRR_X_MOD_TEMP: float = Field(..., description="Interaction term (IRRADIATION * MODULE_TEMP)")
    TIME_DECIMAL: float = Field(..., ge=0.0, le=24.0, description="Continuous decimal hour [0.0 - 24.0]")
    HOUR_SIN: float = Field(..., ge=-1.0, le=1.0, description="Sine component of hour")
    HOUR_COS: float = Field(..., ge=-1.0, le=1.0, description="Cosine component of hour")
    IS_DAYLIGHT: int = Field(..., ge=0, le=1, description="Binary daylight flag (1=Day, 0=Night)")
    IS_PLANT_2: int = Field(..., ge=0, le=1, description="Plant flag (0=Plant 1, 1=Plant 2)")
    DAY_OF_YEAR: int = Field(..., ge=1, le=366, description="Julian day of year [1 - 366]")

class RawTelemetryRequest(BaseModel):
    irradiation: float = Field(..., ge=0.0, le=2.0, description="Measured solar irradiance in kW/m²")
    module_temp: float = Field(..., ge=-10.0, le=90.0, description="Measured panel surface temperature in °C")
    ambient_temp: float = Field(..., ge=-10.0, le=60.0, description="Measured ambient temperature in °C")
    hour: float = Field(12.0, ge=0.0, le=24.0, description="Decimal hour of day (e.g. 13.5 for 13:30)")
    day_of_year: int = Field(160, ge=1, le=366, description="Julian day of year")
    plant_id: int = Field(1, ge=1, le=2, description="Target solar plant (1 or 2)")

# ==============================================================================
# ENDPOINTS
# ==============================================================================
@app.get("/", tags=["System Information"])
def root_info() -> Dict[str, Any]:
    """Check API operational status and system details."""
    return {
        "status": "ONLINE",
        "application": APP_NAME,
        "version": APP_VERSION,
        "documentation": "/docs",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health", tags=["System Information"])
def health_check() -> Dict[str, Any]:
    """Verifies that all model binaries, configurations, and datasets are operational."""
    checks = verify_system_integrity()
    all_healthy = all(checks.values())
    
    if not all_healthy:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"status": "UNHEALTHY", "failed_checks": checks}
        )
        
    return {
        "status": "HEALTHY",
        "system_checks": checks,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/plants", tags=["Analytics & KPIs"])
def get_plants_info() -> Dict[str, Any]:
    """Returns metadata and comparative performance for Plant 1 and Plant 2."""
    try:
        summary_df = get_plant_comparison_summary()
        return {
            "status": "SUCCESS",
            "plants": summary_df.to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/summary", tags=["Analytics & KPIs"])
def get_facility_summary(plant_id: Optional[int] = Query(None, ge=1, le=2, description="Optional plant filter (1 or 2)")) -> Dict[str, Any]:
    """Returns high-level generation KPIs, peak capacity, and energy totals."""
    try:
        df = filter_solar_data(plant_id=plant_id) if plant_id else None
        kpis = get_overall_kpis(df)
        return {
            "status": "SUCCESS",
            "filter_applied": f"Plant {plant_id}" if plant_id else "All Plants",
            "kpis": kpis
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/trends", tags=["Analytics & KPIs"])
def get_trends() -> Dict[str, Any]:
    """Returns 24-hour diurnal solar generation and weather curves."""
    try:
        trends_df = get_diurnal_generation_trends()
        return {
            "status": "SUCCESS",
            "total_intervals": len(trends_df),
            "trends": trends_df.to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/inverters", tags=["Inverter Health"])
def get_inverter_status(plant_id: Optional[int] = Query(None, ge=1, le=2)) -> Dict[str, Any]:
    """Returns individual inverter performance rankings and fault classifications."""
    try:
        inv_df = get_inverter_rankings(plant_id=plant_id)
        return {
            "status": "SUCCESS",
            "total_inverters": len(inv_df),
            "inverters": inv_df.to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict", tags=["Forecasting Inference"])
def predict_power(request: PredictionRequest) -> Dict[str, Any]:
    """
    Accepts full 12-feature schema and returns predicted DC and AC power outputs.
    """
    try:
        service = get_prediction_service()
        payload = request.model_dump()
        result = service.predict_single(payload)
        return result
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@app.post("/predict/raw", tags=["Forecasting Inference"])
def predict_from_raw(request: RawTelemetryRequest) -> Dict[str, Any]:
    """
    Accepts intuitive raw weather readings and auto-calculates feature transformations.
    """
    try:
        service = get_prediction_service()
        result = service.predict_from_raw_telemetry(
            irradiation=request.irradiation,
            module_temp=request.module_temp,
            ambient_temp=request.ambient_temp,
            hour=request.hour,
            day_of_year=request.day_of_year,
            plant_id=request.plant_id
        )
        return result
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

if __name__ == "__main__":
    print("=" * 70)
    print("TESTING FASTAPI BACKEND DIRECT INVOCATION")
    print("=" * 70)

    # 1. Test Root
    res_root = root_info()
    print(f"1. GET /          : Status {res_root['status']} -> {res_root['application']}")

    # 2. Test Health
    res_health = health_check()
    print(f"2. GET /health    : Status {res_health['status']}")

    # 3. Test Summary
    res_sum = get_facility_summary(plant_id=1)
    print(f"3. GET /summary   : Filter: {res_sum['filter_applied']} -> Mean AC: {res_sum['kpis']['mean_ac_power_kw']} kW")

    # 4. Test Predict Raw
    sample_raw = RawTelemetryRequest(
        irradiation=0.80,
        module_temp=50.0,
        ambient_temp=33.0,
        hour=12.5,
        plant_id=1
    )
    res_pred = predict_from_raw(sample_raw)
    print(f"4. POST /predict  : Status {res_pred['status']}")
    print(f"   -> Predicted DC: {res_pred['predicted_dc_power_kw']:.2f} kW")
    print(f"   -> Predicted AC: {res_pred['predicted_ac_power_kw']:.2f} kW")
    print(f"   -> Efficiency  : {res_pred['inverter_efficiency_pct']:.2f}%")
