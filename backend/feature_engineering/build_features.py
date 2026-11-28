"""Create time-based and domain-informed features."""

import pandas as pd

def add_time_features(df: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
    result = df.copy()
    ts = pd.to_datetime(result[timestamp_col], errors="coerce")
    result["hour"] = ts.dt.hour
    result["day"] = ts.dt.day
    result["month"] = ts.dt.month
    result["day_of_year"] = ts.dt.dayofyear
    return result
