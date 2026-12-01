import os
import xarray as xr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# preprocess -> Scripts -> Climate_downscaling_GAN
PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))

GRIB_FILE = os.path.join(PROJECT_DIR, "Temp_Extract", "data.grib")

print("GRIB FILE:", GRIB_FILE)

ds = xr.open_dataset(
    GRIB_FILE,
    engine="cfgrib",
    backend_kwargs={
        "filter_by_keys": {"shortName": "tp"},
        "indexpath": ""
    }
)

print(ds)

print("\nTime:")
print(ds.time.values)

print("\nStep:")
print(ds.step.values)

print("\nValid Time:")
print(ds.valid_time.values)