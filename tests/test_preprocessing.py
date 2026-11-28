"""
Unit Tests for Data Preprocessing and Feature Engineering Modules
Tests missing value analysis, cyclical time features, thermodynamic features, and data leakage checks.
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.data_processing.clean_data import analyze_missing_values, handle_missing_values
from backend.feature_engineering.time_features import extract_time_features
from backend.feature_engineering.weather_features import extract_weather_features
from backend.models.model_utils import (
    INPUT_FEATURES,
    SPLIT_DATE_THRESHOLD,
    split_chronological_data
)
from backend.config import FEATURED_DATA_PATH

class TestPreprocessing(unittest.TestCase):

    def test_missing_values_analysis(self):
        """Verify analyze_missing_values accurately counts null values across columns."""
        df = pd.DataFrame({
            "A": [1, 2, np.nan, 4],
            "B": [10.0, 20.0, 30.0, 40.0],
            "C": [np.nan, np.nan, np.nan, 1.0]
        })
        summary = analyze_missing_values(df, "TestDF")
        self.assertEqual(summary.loc[summary['column'] == 'A', 'missing_count'].values[0], 1)
        self.assertEqual(summary.loc[summary['column'] == 'B', 'missing_count'].values[0], 0)
        self.assertEqual(summary.loc[summary['column'] == 'C', 'missing_count'].values[0], 3)

    def test_time_features_extraction(self):
        """Verify continuous decimal hour and cyclical sine/cosine extraction."""
        test_df = pd.DataFrame({
            "DATE_TIME": pd.to_datetime(["2020-05-15 12:30:00", "2020-05-15 00:00:00", "2020-05-15 18:45:00"])
        })
        res = extract_time_features(test_df)
        self.assertAlmostEqual(res.loc[0, "TIME_DECIMAL"], 12.5)
        self.assertAlmostEqual(res.loc[1, "TIME_DECIMAL"], 0.0)
        self.assertAlmostEqual(res.loc[2, "TIME_DECIMAL"], 18.75)

        self.assertTrue((res["HOUR_SIN"].between(-1.0, 1.0)).all())
        self.assertTrue((res["HOUR_COS"].between(-1.0, 1.0)).all())
        self.assertEqual(res.loc[0, "IS_DAYLIGHT"], 1)
        self.assertEqual(res.loc[1, "IS_DAYLIGHT"], 0)

    def test_weather_features_extraction(self):
        """Verify thermal gradient and irradiance interaction terms."""
        wthr_df = pd.DataFrame({
            "PLANT_ID": [4135001, 4135001],
            "DATE_TIME": pd.to_datetime(["2020-05-15 12:00:00", "2020-05-15 12:15:00"]),
            "AMBIENT_TEMPERATURE": [30.0, 32.0],
            "MODULE_TEMPERATURE": [50.0, 54.0],
            "IRRADIATION": [0.80, 0.85]
        })
        res = extract_weather_features(wthr_df)
        self.assertAlmostEqual(res.loc[0, "TEMP_DIFF"], 20.0)
        self.assertAlmostEqual(res.loc[1, "TEMP_DIFF"], 22.0)
        self.assertAlmostEqual(res.loc[0, "IRR_X_MOD_TEMP"], 0.80 * 50.0)
        self.assertIn("EFFECTIVE_IRRADIANCE", res.columns)

    def test_chronological_split_no_leakage(self):
        """Verify chronological split strictly guarantees train < test with zero overlap."""
        df = pd.read_csv(FEATURED_DATA_PATH)
        train_df, test_df = split_chronological_data(df, SPLIT_DATE_THRESHOLD)

        train_max = pd.to_datetime(train_df["DATE_TIME"]).max()
        test_min = pd.to_datetime(test_df["DATE_TIME"]).min()

        self.assertLess(train_max, test_min, "Data leakage detected: train dates overlap test dates!")
        self.assertEqual(len(train_df), 106952)
        self.assertEqual(len(test_df), 29524)

if __name__ == '__main__':
    unittest.main()
