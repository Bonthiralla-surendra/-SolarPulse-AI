"""
Model Inference and Prediction Services Module
"""
from backend.models.predict import SolarPowerPredictor
from backend.models.prediction_service import PredictionService

__all__ = ["SolarPowerPredictor", "PredictionService"]
