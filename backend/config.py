"""
Phase 11 Task 3: Backend Configuration Module
Centralizes project paths, dataset locations, model filenames, and system constants.
All paths are dynamically resolved relative to the project root (zero hardcoded absolute paths).
"""

from pathlib import Path
from typing import Dict, List
import logging

def get_logger(name: str = "solar_power_app") -> logging.Logger:
    """Returns a pre-configured standardized logger for application tracing."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

# ==============================================================================
# 1. DYNAMIC BASE DIRECTORIES
# ==============================================================================
# Resolve the project root: c:/Users/.../solar_power_generation
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Core project folders
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
DOCS_DIR = PROJECT_ROOT / "docs"
FIGURES_DIR = DOCS_DIR / "figures"
TESTS_DIR = PROJECT_ROOT / "tests"

# ==============================================================================
# 2. DATASET PATHS
# ==============================================================================
# Master engineered dataset (Primary dataset for ML and dashboard analytics)
FEATURED_DATA_PATH = PROCESSED_DATA_DIR / "featured_solar_generation.csv"

# Pre-feature merged dataset (Baseline from Phase 3)
MERGED_DATA_PATH = PROCESSED_DATA_DIR / "merged_solar_generation.csv"

# Cleaned individual plant generation and weather files
CLEANED_PLANT1_GEN_PATH = PROCESSED_DATA_DIR / "cleaned_generation_plant1.csv"
CLEANED_PLANT2_GEN_PATH = PROCESSED_DATA_DIR / "cleaned_generation_plant2.csv"
CLEANED_PLANT1_WEATHER_PATH = PROCESSED_DATA_DIR / "cleaned_weather_plant1.csv"
CLEANED_PLANT2_WEATHER_PATH = PROCESSED_DATA_DIR / "cleaned_weather_plant2.csv"

# ==============================================================================
# 3. PRODUCTION MACHINE LEARNING MODEL PATHS
# ==============================================================================
# Production Champion Models (Phase 10)
FINAL_DC_MODEL_PATH = SAVED_MODELS_DIR / "final_dc_power_model.pkl"
FINAL_AC_MODEL_PATH = SAVED_MODELS_DIR / "final_ac_power_model.pkl"
MODEL_METADATA_PATH = SAVED_MODELS_DIR / "model_metadata.json"

# Baseline and Prior Phase Models (Preserved for comparison)
LINEAR_DC_MODEL_PATH = SAVED_MODELS_DIR / "linear_regression_dc.pkl"
LINEAR_AC_MODEL_PATH = SAVED_MODELS_DIR / "linear_regression_ac.pkl"
RIDGE_DC_MODEL_PATH = SAVED_MODELS_DIR / "ridge_regression_dc.pkl"
RIDGE_AC_MODEL_PATH = SAVED_MODELS_DIR / "ridge_regression_ac.pkl"
DUMMY_DC_MODEL_PATH = SAVED_MODELS_DIR / "dummy_regressor_dc.pkl"
DUMMY_AC_MODEL_PATH = SAVED_MODELS_DIR / "dummy_regressor_ac.pkl"

# ==============================================================================
# 4. MODEL SCHEMA & FEATURE SPECIFICATIONS
# ==============================================================================
INPUT_FEATURES: List[str] = [
    "IRRADIATION",
    "EFFECTIVE_IRRADIANCE",
    "MODULE_TEMPERATURE",
    "AMBIENT_TEMPERATURE",
    "TEMP_DIFF",
    "IRR_X_MOD_TEMP",
    "TIME_DECIMAL",
    "HOUR_SIN",
    "HOUR_COS",
    "IS_DAYLIGHT",
    "IS_PLANT_2",
    "DAY_OF_YEAR"
]

TARGET_DC: str = "DC_POWER_KW"
TARGET_AC: str = "AC_POWER"

# Strict exclusion list to prevent data leakage in production
LEAKAGE_EXCLUSIONS: List[str] = [
    "DAILY_YIELD",
    "TOTAL_YIELD",
    "DC_POWER",
    "AC_POWER"
]

# ==============================================================================
# 5. APPLICATION & DASHBOARD CONFIGURATION
# ==============================================================================
APP_NAME: str = "Solar Power Generation Monitoring & Forecasting Engine"
APP_VERSION: str = "1.0.0"
TELEMETRY_INTERVAL_MINUTES: int = 15

# Historical Date Horizons in Dataset
DATASET_START_DATE: str = "2020-05-15"
DATASET_END_DATE: str = "2020-06-17"
SPLIT_TEST_START_DATE: str = "2020-06-11 00:00:00"

PLANT_LABELS: Dict[int, str] = {
    0: "Plant 1",
    1: "Plant 2"
}

# ==============================================================================
# 6. SYSTEM HEALTH AND INTEGRITY CHECKS
# ==============================================================================
def verify_system_integrity() -> Dict[str, bool]:
    """
    Validates that all critical data and model dependencies are present.
    Returns a dictionary of status checks.
    """
    checks = {
        "project_root_exists": PROJECT_ROOT.exists(),
        "processed_dir_exists": PROCESSED_DATA_DIR.exists(),
        "featured_dataset_exists": FEATURED_DATA_PATH.exists(),
        "saved_models_dir_exists": SAVED_MODELS_DIR.exists(),
        "final_dc_model_exists": FINAL_DC_MODEL_PATH.exists(),
        "final_ac_model_exists": FINAL_AC_MODEL_PATH.exists(),
        "model_metadata_exists": MODEL_METADATA_PATH.exists(),
    }
    return checks

if __name__ == "__main__":
    print("=" * 70)
    print("BACKEND CONFIGURATION AUDIT")
    print("=" * 70)
    print(f"Project Root Resolved: {PROJECT_ROOT}")
    print(f"Dataset Path         : {FEATURED_DATA_PATH.relative_to(PROJECT_ROOT)}")
    print(f"DC Model Path        : {FINAL_DC_MODEL_PATH.relative_to(PROJECT_ROOT)}")
    print(f"AC Model Path        : {FINAL_AC_MODEL_PATH.relative_to(PROJECT_ROOT)}")
    
    print("\nSystem Health Verification:")
    all_ok = True
    for item, status in verify_system_integrity().items():
        state = "[OK]" if status else "[MISSING]"
        if not status:
            all_ok = False
        print(f"  {state:<10} {item}")
    
    print(f"\nConfiguration Health Status: {'100% OPERATIONAL' if all_ok else 'ATTENTION NEEDED'}")
