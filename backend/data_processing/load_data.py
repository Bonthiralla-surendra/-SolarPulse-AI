"""
load_data.py
------------
Module for discovering and loading raw solar power generation and
weather sensor datasets.

Author: Solar Power Generation Team
Phase: 1 - Dataset Understanding and Inspection
"""

from pathlib import Path
import os
from typing import Dict, Any, List
import pandas as pd

# Define project directories relative to this file
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Expected file names for the solar project
EXPECTED_DATASETS = {
    "Plant_1_Generation_Data.csv": "Plant 1 Generation Dataset",
    "Plant_1_Weather_Sensor_Data.csv": "Plant 1 Weather Sensor Dataset",
    "Plant_2_Generation_Data.csv": "Plant 2 Generation Dataset",
    "Plant_2_Weather_Sensor_Data.csv": "Plant 2 Weather Sensor Dataset",
}


def discover_raw_files(directory: Path = RAW_DATA_DIR) -> List[Dict[str, Any]]:
    """
    Scan the raw data directory, identify CSV files, file sizes, accessibility,
    and categorize them into generation or weather datasets.
    
    Parameters
    ----------
    directory : Path
        Directory to scan (defaults to data/raw).
        
    Returns
    -------
    List[Dict[str, Any]]
        List of dictionaries with file metadata.
    """
    if not directory.exists():
        raise FileNotFoundError(f"The raw data directory does not exist: {directory}")

    discovered_files = []

    for item in sorted(directory.iterdir()):
        # Skip hidden files or gitkeep if needed, but note their presence
        if item.name.startswith(".") and item.name != ".gitkeep":
            continue

        file_info = {
            "filename": item.name,
            "format": item.suffix.lower() if item.suffix else "No extension",
            "is_accessible": False,
            "size_bytes": 0,
            "size_mb": 0.0,
            "category": "Unknown",
            "is_expected": item.name in EXPECTED_DATASETS or item.name == ".gitkeep",
        }

        # Check access and size
        if item.is_file():
            try:
                # Check readability
                file_info["is_accessible"] = os.access(item, os.R_OK)
                size_bytes = item.stat().st_size
                file_info["size_bytes"] = size_bytes
                file_info["size_mb"] = round(size_bytes / (1024 * 1024), 2)
            except Exception as e:
                file_info["accessibility_error"] = str(e)

        # Categorize
        name_lower = item.name.lower()
        if "generation" in name_lower and file_info["format"] == ".csv":
            file_info["category"] = "Generation Dataset"
        elif "weather" in name_lower and file_info["format"] == ".csv":
            file_info["category"] = "Weather Sensor Dataset"
        elif item.name == ".gitkeep":
            file_info["category"] = "Git Directory Placeholder"
        else:
            file_info["category"] = "Unexpected / Other"

        discovered_files.append(file_info)

    return discovered_files


def load_csv(filename: str, directory: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """
    Safely load a CSV file from the raw data directory as a pandas DataFrame.
    
    Parameters
    ----------
    filename : str
        Name of the CSV file.
    directory : Path
        Folder containing the CSV file.
        
    Returns
    -------
    pd.DataFrame
        Loaded dataset as a pandas DataFrame.
        
    Raises
    ------
    FileNotFoundError
        If file does not exist.
    ValueError
        If file is not a CSV.
    """
    if not filename.endswith(".csv"):
        raise ValueError(f"Expected a .csv file, got '{filename}'.")

    target_path = directory / filename

    if not target_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at: {target_path}\n"
            f"Please verify that '{filename}' is present in '{directory}'."
        )

    try:
        # Load CSV using pandas
        df = pd.read_csv(target_path)
        print(f"[SUCCESS] Loaded '{filename}' successfully ({len(df):,} rows, {len(df.columns)} columns).")
        return df
    except Exception as err:
        print(f"[ERROR] Failed to read '{filename}': {err}")
        raise


def load_plant1_generation() -> pd.DataFrame:
    """Load Plant 1 Generation Data."""
    return load_csv("Plant_1_Generation_Data.csv")


def load_plant1_weather() -> pd.DataFrame:
    """Load Plant 1 Weather Sensor Data."""
    return load_csv("Plant_1_Weather_Sensor_Data.csv")


def load_plant2_generation() -> pd.DataFrame:
    """Load Plant 2 Generation Data."""
    return load_csv("Plant_2_Generation_Data.csv")


def load_plant2_weather() -> pd.DataFrame:
    """Load Plant 2 Weather Sensor Data."""
    return load_csv("Plant_2_Weather_Sensor_Data.csv")


def load_all_raw_datasets() -> Dict[str, pd.DataFrame]:
    """
    Load all four raw solar datasets independently and return them in a dictionary.
    
    Returns
    -------
    Dict[str, pd.DataFrame]
        Dictionary with keys:
        - 'plant_1_generation'
        - 'plant_1_weather'
        - 'plant_2_generation'
        - 'plant_2_weather'
    """
    print("--- Loading All Solar Datasets Independently ---")
    datasets = {
        "plant_1_generation": load_plant1_generation(),
        "plant_1_weather": load_plant1_weather(),
        "plant_2_generation": load_plant2_generation(),
        "plant_2_weather": load_plant2_weather(),
    }
    print("All datasets loaded successfully into memory without modifying source files.\n")
    return datasets


if __name__ == "__main__":
    print("==================================================")
    print(" TASK 1: DATASET FILE DISCOVERY")
    print("==================================================")
    discovered = discover_raw_files()
    for f in discovered:
        status = "ACCESSIBLE" if f["is_accessible"] else "INACCESSIBLE"
        expected = "EXPECTED" if f["is_expected"] else "UNEXPECTED"
        print(
            f"- File: {f['filename']:<35} | Format: {f['format']:<6} | "
            f"Size: {f['size_mb']:>5.2f} MB | {status} | "
            f"Category: {f['category']:<23} | {expected}"
        )

    print("\n==================================================")
    print(" TASK 2: LOAD DATASETS INDEPENDENTLY")
    print("==================================================")
    all_dfs = load_all_raw_datasets()
    print("Summary of in-memory DataFrames:")
    for name, df in all_dfs.items():
        print(f"  - {name}: {df.shape[0]} rows x {df.shape[1]} columns")
