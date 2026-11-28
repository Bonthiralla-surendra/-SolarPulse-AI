"""
Time-based Feature Engineering Module
Extracts calendar, diurnal, and cyclical trigonometric features from DATE_TIME.
"""

from pathlib import Path
import numpy as np
import pandas as pd

def extract_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts time-based features from the DATE_TIME column.
    
    Features created:
      1. HOUR: Integer hour (0-23)
      2. TIME_DECIMAL: Continuous decimal hour (hour + minute / 60) for 15-min precision
      3. DAY: Day of the month (1-31)
      4. MONTH: Month of the year (5=May, 6=June)
      5. DAY_OF_YEAR: Day of the year (1-366)
      6. WEEKDAY: Day of the week (0=Monday, ..., 6=Sunday)
      7. IS_WEEKEND: Binary flag (1 if Saturday or Sunday, else 0)
      8. TIME_OF_DAY: Categorical diurnal bracket (Night, Early Morning, Morning, Midday, Afternoon, Evening)
      9. IS_DAYLIGHT: Binary flag (1 if 06:00 <= time <= 18:30, else 0)
     10. HOUR_SIN, HOUR_COS: Cyclical trigonometric projections on the unit circle
     11. MONTH_SIN, MONTH_COS: Cyclical monthly trigonometric projections
    """
    df = df.copy()

    # 1. Ensure DATE_TIME is datetime format
    if not pd.api.types.is_datetime64_any_dtype(df['DATE_TIME']):
        df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'])

    # 2. Extract calendar components
    df['HOUR'] = df['DATE_TIME'].dt.hour
    df['MINUTE'] = df['DATE_TIME'].dt.minute
    # Continuous decimal hour: 14:15 -> 14.25, 14:30 -> 14.5, 14:45 -> 14.75
    df['TIME_DECIMAL'] = df['HOUR'] + (df['MINUTE'] / 60.0)
    df['DAY'] = df['DATE_TIME'].dt.day
    df['MONTH'] = df['DATE_TIME'].dt.month
    df['DAY_OF_YEAR'] = df['DATE_TIME'].dt.day_of_year
    df['WEEKDAY'] = df['DATE_TIME'].dt.day_of_week
    df['IS_WEEKEND'] = df['WEEKDAY'].isin([5, 6]).astype(int)

    # 3. Diurnal solar category
    # Solar physics boundaries observed in Phase 4 EDA:
    # Sunrise ~05:45, Peak solar elevation 10:00-14:00, Sunset ~18:30
    conditions = [
        (df['TIME_DECIMAL'] < 5.75) | (df['TIME_DECIMAL'] >= 19.0),
        (df['TIME_DECIMAL'] >= 5.75) & (df['TIME_DECIMAL'] < 8.0),
        (df['TIME_DECIMAL'] >= 8.0) & (df['TIME_DECIMAL'] < 11.0),
        (df['TIME_DECIMAL'] >= 11.0) & (df['TIME_DECIMAL'] < 14.5),
        (df['TIME_DECIMAL'] >= 14.5) & (df['TIME_DECIMAL'] < 17.5),
        (df['TIME_DECIMAL'] >= 17.5) & (df['TIME_DECIMAL'] < 19.0),
    ]
    choices = [
        'Night',
        'Early_Morning',
        'Morning',
        'Midday',
        'Afternoon',
        'Evening'
    ]
    df['TIME_OF_DAY'] = np.select(conditions, choices, default='Night')

    # Binary astronomical daylight indicator (06:00 to 18:30)
    df['IS_DAYLIGHT'] = ((df['TIME_DECIMAL'] >= 6.0) & (df['TIME_DECIMAL'] <= 18.5)).astype(int)

    # 4. Cyclical Trigonometric Transformations
    # 24-hour cycle: period = 24
    angle_hour = 2.0 * np.pi * (df['TIME_DECIMAL'] / 24.0)
    df['HOUR_SIN'] = np.sin(angle_hour)
    df['HOUR_COS'] = np.cos(angle_hour)

    # 12-month cycle: period = 12
    angle_month = 2.0 * np.pi * (df['MONTH'] / 12.0)
    df['MONTH_SIN'] = np.sin(angle_month)
    df['MONTH_COS'] = np.cos(angle_month)

    # Drop intermediate minute helper to keep dataframe clean
    df = df.drop(columns=['MINUTE'])

    return df

def test_time_features():
    data_path = Path("data/processed/merged_solar_generation.csv")
    df = pd.read_csv(data_path, nrows=5000)
    df_feat = extract_time_features(df)
    
    print("=" * 60)
    print("TASK 3: TIME-BASED FEATURE ENGINEERING VERIFICATION")
    print("=" * 60)
    new_cols = [
        'HOUR', 'TIME_DECIMAL', 'DAY', 'MONTH', 'DAY_OF_YEAR',
        'WEEKDAY', 'IS_WEEKEND', 'TIME_OF_DAY', 'IS_DAYLIGHT',
        'HOUR_SIN', 'HOUR_COS', 'MONTH_SIN', 'MONTH_COS'
    ]
    print(f"Total New Time Features Created: {len(new_cols)}")
    print("\n--- Sample of Extracted Time Features ---")
    print(df_feat[['DATE_TIME'] + new_cols[:7]].head(6).to_string())
    print("\n--- Sample of Cyclical and Diurnal Features ---")
    print(df_feat[['DATE_TIME', 'TIME_DECIMAL', 'TIME_OF_DAY', 'IS_DAYLIGHT', 'HOUR_SIN', 'HOUR_COS']].iloc[20:26].to_string())
    
    print("\n--- Distribution of TIME_OF_DAY ---")
    print(df_feat['TIME_OF_DAY'].value_counts())
    
    print("\n--- Cyclical Encoding Proof (Unit Circle Radius r^2 = sin^2 + cos^2) ---")
    radii = df_feat['HOUR_SIN']**2 + df_feat['HOUR_COS']**2
    print(f"Mean unit radius: {radii.mean():.6f} (Must be exactly 1.000000)")

if __name__ == "__main__":
    test_time_features()
