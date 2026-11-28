"""
Phase 11 Task 4: Data Loader Module
Provides high-performance, cached, and validated data access for solar datasets.
"""

import sys
from pathlib import Path
from typing import Optional, Dict, Any, List
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.config import (
    FEATURED_DATA_PATH,
    MERGED_DATA_PATH,
    CLEANED_PLANT1_GEN_PATH,
    CLEANED_PLANT2_GEN_PATH
)

# Global in-memory cache to prevent redundant disk I/O
_CACHED_FEATURED_DATA: Optional[pd.DataFrame] = None
_CACHED_MERGED_DATA: Optional[pd.DataFrame] = None

def load_featured_data(use_cache: bool = True) -> pd.DataFrame:
    """
    Loads the master featured solar generation dataset (136,476 rows, 40 columns).
    
    Parameters:
        use_cache (bool): If True, reuses the in-memory cached DataFrame
                          to avoid reading 50+ MB from disk on every query.
                          
    Returns:
        pd.DataFrame: Validated DataFrame with DATE_TIME parsed as datetime64.
        
    Raises:
        FileNotFoundError: If the processed CSV does not exist.
    """
    global _CACHED_FEATURED_DATA

    if use_cache and _CACHED_FEATURED_DATA is not None:
        return _CACHED_FEATURED_DATA.copy()

    if not FEATURED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Master featured dataset not found at: {FEATURED_DATA_PATH}\n"
            "Please run Phase 6 feature engineering before launching the backend."
        )

    # Read CSV and parse DATE_TIME into native Pandas Timestamp
    df = pd.read_csv(FEATURED_DATA_PATH)
    
    if df.empty:
        raise ValueError(f"Dataset at {FEATURED_DATA_PATH.name} is empty (0 records found).")

    if 'DATE_TIME' in df.columns:
        df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'])

    # Essential column validation
    required_core_cols = ['DATE_TIME', 'DC_POWER_KW', 'AC_POWER', 'IRRADIATION', 'IS_PLANT_2']
    missing_cols = [c for c in required_core_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Corrupt dataset detected: missing essential columns {missing_cols} in {FEATURED_DATA_PATH.name}"
        )

    if use_cache:
        _CACHED_FEATURED_DATA = df

    return df.copy()

def load_plant_data(plant_id: int = 1, use_cache: bool = True) -> pd.DataFrame:
    """
    Loads data filtered specifically for a single solar power plant.
    
    Parameters:
        plant_id (int): 1 for Plant 1 (IS_PLANT_2=0), 2 for Plant 2 (IS_PLANT_2=1).
        use_cache (bool): Whether to leverage memory caching.
        
    Returns:
        pd.DataFrame: Plant-specific solar generation and weather readings.
    """
    if plant_id not in [1, 2]:
        raise ValueError(f"Invalid plant_id: {plant_id}. Supported plant IDs are 1 or 2.")

    df = load_featured_data(use_cache=use_cache)
    plant_mask = (df['IS_PLANT_2'] == 1) if plant_id == 2 else (df['IS_PLANT_2'] == 0)
    return df[plant_mask].copy()

def load_merged_data(use_cache: bool = True) -> pd.DataFrame:
    """
    Loads the unfeatured merged dataset from Phase 3 if needed for baseline comparisons.
    """
    global _CACHED_MERGED_DATA

    if use_cache and _CACHED_MERGED_DATA is not None:
        return _CACHED_MERGED_DATA.copy()

    if not MERGED_DATA_PATH.exists():
        raise FileNotFoundError(f"Merged dataset not found at: {MERGED_DATA_PATH}")

    df = pd.read_csv(MERGED_DATA_PATH)
    if df.empty:
        raise ValueError(f"Merged dataset at {MERGED_DATA_PATH.name} is empty (0 records found).")

    if 'DATE_TIME' in df.columns:
        df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'])

    if use_cache:
        _CACHED_MERGED_DATA = df

    return df.copy()

def get_dataset_metadata() -> Dict[str, Any]:
    """
    Returns high-level structural metadata about the primary solar dataset.
    """
    df = load_featured_data(use_cache=True)
    
    min_date = df['DATE_TIME'].min().strftime('%Y-%m-%d %H:%M:%S')
    max_date = df['DATE_TIME'].max().strftime('%Y-%m-%d %H:%M:%S')
    total_days = (df['DATE_TIME'].max() - df['DATE_TIME'].min()).days + 1
    inverters: List[str] = sorted(df['SOURCE_KEY'].unique().tolist()) if 'SOURCE_KEY' in df.columns else []
    p1_inverters = sorted(df[df['IS_PLANT_2'] == 0]['SOURCE_KEY'].unique().tolist()) if 'SOURCE_KEY' in df.columns else []
    p2_inverters = sorted(df[df['IS_PLANT_2'] == 1]['SOURCE_KEY'].unique().tolist()) if 'SOURCE_KEY' in df.columns else []

    return {
        "filename": FEATURED_DATA_PATH.name,
        "total_records": len(df),
        "total_columns": len(df.columns),
        "date_range": {
            "start": min_date,
            "end": max_date,
            "total_days": total_days
        },
        "plants": {
            "Plant 1": int((df['IS_PLANT_2'] == 0).sum()),
            "Plant 2": int((df['IS_PLANT_2'] == 1).sum())
        },
        "plant_ids": [4135001, 4136001],
        "total_unique_inverters": len(inverters),
        "inverters": inverters,
        "plant_1_inverters": p1_inverters,
        "plant_2_inverters": p2_inverters,
        "memory_usage_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)
    }

def clear_cache():
    """Flushes in-memory cache to force fresh disk reads."""
    global _CACHED_FEATURED_DATA, _CACHED_MERGED_DATA
    _CACHED_FEATURED_DATA = None
    _CACHED_MERGED_DATA = None

if __name__ == "__main__":
    print("=" * 70)
    print("DATA LOADER VERIFICATION & BENCHMARK")
    print("=" * 70)
    import time

    t0 = time.time()
    df1 = load_featured_data(use_cache=False)
    t_disk = time.time() - t0
    print(f"Disk Load Time  : {t_disk:.4f} seconds ({len(df1):,} rows, {len(df1.columns)} cols)")

    t0 = time.time()
    df2 = load_featured_data(use_cache=True)
    t_cache = time.time() - t0
    print(f"Cached Load Time: {t_cache:.6f} seconds ({t_disk / max(t_cache, 1e-6):.1f}x speedup!)")

    print("\nDataset Metadata Summary:")
    meta = get_dataset_metadata()
    for k, v in meta.items():
        print(f"  {k:<22}: {v}")
