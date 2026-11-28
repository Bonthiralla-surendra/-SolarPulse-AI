"""
Unit Tests for Data Loading Module (backend/data_processing/data_loader.py)
Tests file presence, schema validation, plant filtering, metadata, and memory caching.
"""

import sys
import unittest
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, FEATURED_DATA_PATH
from backend.data_processing.data_loader import (
    load_featured_data,
    load_merged_data,
    load_plant_data,
    get_dataset_metadata,
    clear_cache
)

class TestDataLoading(unittest.TestCase):

    def setUp(self):
        clear_cache()

    def test_raw_dataset_files_exist(self):
        """Verify all 4 raw solar plant generation and weather sensor CSVs exist."""
        raw_files = [
            RAW_DATA_DIR / "Plant_1_Generation_Data.csv",
            RAW_DATA_DIR / "Plant_1_Weather_Sensor_Data.csv",
            RAW_DATA_DIR / "Plant_2_Generation_Data.csv",
            RAW_DATA_DIR / "Plant_2_Weather_Sensor_Data.csv"
        ]
        for fpath in raw_files:
            self.assertTrue(fpath.exists(), f"Raw file missing: {fpath}")
            self.assertGreater(fpath.stat().st_size, 0)

    def test_featured_master_dataset_loading(self):
        """Verify master featured dataset loads with exact expected shape and types."""
        df = load_featured_data(use_cache=True)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 136476, "Featured dataset must have 136,476 rows.")
        self.assertEqual(len(df.columns), 40, "Featured dataset must have 40 columns.")
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df['DATE_TIME']))

    def test_plant_filtering_data(self):
        """Verify plant data filtering isolates Plant 1 and Plant 2 correctly."""
        p1 = load_plant_data(1)
        p2 = load_plant_data(2)

        self.assertEqual(len(p1), 68778)
        self.assertEqual(len(p2), 67698)
        self.assertEqual(len(p1) + len(p2), 136476)
        self.assertTrue((p1['IS_PLANT_2'] == 0).all())
        self.assertTrue((p2['IS_PLANT_2'] == 1).all())

        with self.assertRaises(ValueError):
            load_plant_data(99)

    def test_dataset_metadata_structure(self):
        """Verify dataset metadata returns expected keys and values."""
        meta = get_dataset_metadata()
        self.assertIsInstance(meta, dict)
        self.assertEqual(meta["total_records"], 136476)
        self.assertEqual(meta["total_unique_inverters"], 44)
        self.assertIn("Plant 1", meta["plants"])
        self.assertIn("Plant 2", meta["plants"])
        self.assertEqual(meta["plants"]["Plant 1"], 68778)
        self.assertEqual(meta["plants"]["Plant 2"], 67698)

if __name__ == '__main__':
    unittest.main()
