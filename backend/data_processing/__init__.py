"""
Data Loading and Telemetry Processing Backend Module
"""
from backend.data_processing.data_loader import (
    load_merged_data,
    load_featured_data,
    get_dataset_metadata
)
from backend.data_processing.dashboard_service import (
    filter_solar_data,
    get_overall_kpis,
    get_plant_comparison_summary,
    get_inverter_rankings,
    get_diurnal_generation_trends
)

__all__ = [
    "load_merged_data",
    "load_featured_data",
    "get_dataset_metadata",
    "filter_solar_data",
    "get_overall_kpis",
    "get_plant_comparison_summary",
    "get_inverter_rankings",
    "get_diurnal_generation_trends"
]
