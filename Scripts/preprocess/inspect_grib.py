import os
import cfgrib

# ==========================================================
# PROJECT PATHS
# ==========================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# preprocess -> Scripts -> Climate_downscaling_GAN
PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))

GRIB_FILE = os.path.join(PROJECT_DIR, "Temp_Extract", "data.grib")

print("=" * 70)
print("PROJECT DIRECTORY")
print(PROJECT_DIR)

print("\nGRIB FILE")
print(GRIB_FILE)
print("=" * 70)

# ==========================================================
# OPEN ALL DATASETS
# ==========================================================

datasets = cfgrib.open_datasets(GRIB_FILE)

print(f"\nNumber of datasets found: {len(datasets)}\n")

# ==========================================================
# PRINT INFORMATION
# ==========================================================

for i, ds in enumerate(datasets):

    print("=" * 70)
    print(f"DATASET {i}")
    print("=" * 70)

    print(ds)

    # Print variables
    print("\nVariables:")
    print(list(ds.data_vars))

    # Print time information
    if "time" in ds.coords:

        print("\nFirst 5 timestamps:")
        print(ds.time.values[:5])

        print("\nLast 5 timestamps:")
        print(ds.time.values[-5:])

    # Print dimensions
    print("\nDimensions:")
    print(ds.dims)

    print("\n")