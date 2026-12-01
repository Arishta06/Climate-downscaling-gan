"""
config.py

Central configuration file for the Climate Downscaling GAN project.

All project settings are defined here so that every script
uses the same parameters.

Author: Climate Downscaling GAN Project
"""

from pathlib import Path
import torch

# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent

RAW_DATA_DIR = PROJECT_ROOT / "Raw_Data"
PROCESSED_DATA_DIR = PROJECT_ROOT / "Processed_Data"
TEMP_EXTRACT_DIR = PROJECT_ROOT / "Temp_Extract"

MODELS_DIR = PROJECT_ROOT / "Models"
OUTPUTS_DIR = PROJECT_ROOT / "Outputs"
LOGS_DIR = PROJECT_ROOT / "Logs"

# ==========================================================
# ERA5 VARIABLES
# ==========================================================

ERA5_VARIABLES = {
    "temperature": "t2m",
    "dewpoint": "d2m",
    "u10": "u10",
    "v10": "v10",
    "surface_pressure": "sp",
    "precipitation": "tp",
    "cape": "cape",
    "evaporation": "avg_ie"
}

DERIVED_VARIABLES = {
    "relative_humidity": "rh",
    "specific_humidity": "q"
}

TRAINING_VARIABLES = [
    "temperature",
    "u10",
    "v10",
    "surface_pressure",
    "precipitation",
    "cape",
    "evaporation",
    "relative_humidity",
    "specific_humidity"
]

# ==========================================================
# PATCH SETTINGS
# ==========================================================

PATCH_SIZE = 128
PATCH_STRIDE = 128

# ==========================================================
# LOW RESOLUTION SETTINGS
# ==========================================================

SCALE_FACTOR = 4

# ==========================================================
# PREPROCESSING
# ==========================================================

CHUNK_SIZE = 1          # One day at a time

COMPRESSION = "gzip"
COMPRESSION_LEVEL = 4

# ==========================================================
# TRAINING
# ==========================================================

BATCH_SIZE = 8

LEARNING_RATE = 1e-4

NUM_EPOCHS = 100

NUM_WORKERS = 4

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

# ==========================================================
# RANDOM SEED
# ==========================================================

SEED = 42

# ==========================================================
# PRINT CONFIGURATION
# ==========================================================

if __name__ == "__main__":

    print()

    print("Climate Downscaling GAN Configuration")
    print("-------------------------------------")

    print(f"Project Root      : {PROJECT_ROOT}")

    print(f"Raw Data          : {RAW_DATA_DIR}")

    print(f"Processed Data    : {PROCESSED_DATA_DIR}")

    print(f"Patch Size        : {PATCH_SIZE}")

    print(f"Scale Factor      : {SCALE_FACTOR}")

    print(f"Chunk Size        : {CHUNK_SIZE}")

    print(f"Training Device   : {DEVICE}")

    print()

    print("Training Variables")

    for variable in TRAINING_VARIABLES:
        print(f"  • {variable}")