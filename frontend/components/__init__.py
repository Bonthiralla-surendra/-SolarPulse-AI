"""
Reusable UI and visualization components for the Solar Power Generation Dashboard.
"""
from frontend.components.charts import (
    plot_power_time_series,
    plot_dc_power_time_series,
    plot_ac_power_time_series,
    plot_daily_generation_trend,
    plot_weather_time_series,
    plot_temperature_trends,
    plot_irradiation_time_series,
    plot_ambient_temperature_trend,
    plot_module_temperature_trend,
    plot_dc_vs_ac_scatter,
    plot_irradiance_vs_power,
    plot_irradiance_vs_dc_scatter,
    plot_irradiance_vs_ac_scatter,
    plot_diurnal_profile
)

__all__ = [
    "plot_power_time_series",
    "plot_dc_power_time_series",
    "plot_ac_power_time_series",
    "plot_daily_generation_trend",
    "plot_weather_time_series",
    "plot_temperature_trends",
    "plot_irradiation_time_series",
    "plot_ambient_temperature_trend",
    "plot_module_temperature_trend",
    "plot_dc_vs_ac_scatter",
    "plot_irradiance_vs_power",
    "plot_irradiance_vs_dc_scatter",
    "plot_irradiance_vs_ac_scatter",
    "plot_diurnal_profile"
]
