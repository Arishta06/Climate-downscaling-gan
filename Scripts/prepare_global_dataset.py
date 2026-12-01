import os
import gc
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# ==========================================================
# PATHS
# ==========================================================

OUTPUT_DIR = r"C:\Users\arish\OneDrive\Desktop\Climate_downscaling_GAN\Processed_Data"

CSV_FILES = [
    os.path.join(OUTPUT_DIR, "2026-07-10.csv"),
    os.path.join(OUTPUT_DIR, "2026-07-11.csv"),
    os.path.join(OUTPUT_DIR, "2026-07-12.csv"),
    os.path.join(OUTPUT_DIR, "2026-07-13.csv"),
    os.path.join(OUTPUT_DIR, "2026-07-14.csv"),
    os.path.join(OUTPUT_DIR, "2026-07-15.csv")
]

DATASET_FILE = os.path.join(OUTPUT_DIR, "Dataset.npz")
META_FILE = os.path.join(OUTPUT_DIR, "Metadata.json")

# ==========================================================
# VARIABLES
# ==========================================================

VARIABLES = [
    "temperature",
    "u_wind",
    "v_wind",
    "cape",
    "surface_pressure",
    "total_precipitation",
    "mean_evaporation_rate",
    "specific_humidity",
    "relative_humidity"
]

# ==========================================================
# PASS 1
# COMPUTE GLOBAL MEAN / STD
# ==========================================================

print("=" * 60)
print("PASS 1 : COMPUTING GLOBAL STATISTICS")
print("=" * 60)

means = {}
stds = {}

latitudes = None
longitudes = None
total_sum = {v: 0.0 for v in VARIABLES}
total_sq = {v: 0.0 for v in VARIABLES}
total_count = 0

for csv_file in CSV_FILES:

    print("Reading", os.path.basename(csv_file))

    df = pd.read_csv(csv_file)

    if latitudes is None:
        latitudes = np.sort(df["latitude"].unique())
        longitudes = np.sort(df["longitude"].unique())

    total_count += len(df)

    for var in VARIABLES:

        x = df[var].to_numpy(np.float64)

        total_sum[var] += x.sum()
        total_sq[var] += (x * x).sum()

    del df
    gc.collect()

print("\nGlobal statistics computed.")

for var in VARIABLES:

    means[var] = total_sum[var] / total_count

    variance = (
        total_sq[var] / total_count
    ) - (means[var] ** 2)

    stds[var] = np.sqrt(max(variance, 1e-12))

print("\nMeans")
for k, v in means.items():
    print(k, v)

print("\nStandard Deviations")
for k, v in stds.items():
    print(k, v)
    # ==========================================================
# PASS 2
# CREATE DATASET
# ==========================================================

print("\n" + "=" * 60)
print("PASS 2 : CREATING DATASET")
print("=" * 60)

HR_ALL = []
LR_ALL = []
TIME_ALL = []

H = len(latitudes)
W = len(longitudes)

for csv_file in CSV_FILES:

    print(f"\nProcessing {os.path.basename(csv_file)}")

    df = pd.read_csv(csv_file)

    df = df.sort_values(["time", "latitude", "longitude"])

    times = sorted(df["time"].unique())

    for i, t in enumerate(times, start=1):

        print(f"Hour {i}/{len(times)} : {t}")

        hour_df = df[df["time"] == t]

        channels = []

        for var in VARIABLES:

            grid = hour_df[var].to_numpy(np.float32).reshape(H, W)

            grid = (grid - means[var]) / (stds[var] + 1e-8)

            channels.append(grid)

        hr = np.stack(channels)

        hr_tensor = torch.from_numpy(hr).unsqueeze(0)

        lr_tensor = F.interpolate(
            hr_tensor,
            size=(181, 360),
            mode="bilinear",
            align_corners=False
        )

        HR_ALL.append(hr)
        LR_ALL.append(lr_tensor.squeeze(0).numpy())
        TIME_ALL.append(t)

        del hour_df
        del channels
        del hr
        del hr_tensor
        del lr_tensor

    del df
    gc.collect()
    # ==========================================================
# SAVE DATASET
# ==========================================================

print("\nStacking arrays...")

HR = np.stack(HR_ALL).astype(np.float32)
LR = np.stack(LR_ALL).astype(np.float32)

print("\nDataset Shapes")
print("HR :", HR.shape)
print("LR :", LR.shape)

print("\nSaving Dataset...")

np.savez_compressed(
    DATASET_FILE,
    hr=HR,
    lr=LR,
    latitudes=latitudes,
    longitudes=longitudes,
    times=np.array(TIME_ALL)
)

metadata = {
    "variables": VARIABLES,
    "mean": {k: float(v) for k, v in means.items()},
    "std": {k: float(v) for k, v in stds.items()},
    "hr_shape": list(HR.shape),
    "lr_shape": list(LR.shape),
    "scale_factor": 4,
    "downsampling": "bilinear interpolation"
}

with open(META_FILE, "w") as f:
    json.dump(metadata, f, indent=4)

print("\nDataset saved successfully.")
print(DATASET_FILE)
print(META_FILE)