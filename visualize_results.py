import os
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

RESULTS_DIR = "results"

GENERATED_FILE = os.path.join(
    RESULTS_DIR,
    "generated_hr.npy"
)

SAVE_DIR = os.path.join(
    RESULTS_DIR,
    "visualizations"
)

os.makedirs(SAVE_DIR, exist_ok=True)


# ============================================================
# VARIABLES
# ============================================================

VARIABLES = [
    "Temperature",
    "U Wind",
    "V Wind",
    "CAPE",
    "Surface Pressure",
    "Total Precipitation",
    "Mean Evaporation Rate",
    "Specific Humidity",
    "Relative Humidity"
]


# ============================================================
# LOAD GENERATED DATA
# ============================================================

print("Loading generated data...")

generated = np.load(GENERATED_FILE)

print("Generated shape:", generated.shape)


# Expected shape:
# (samples, variables, latitude, longitude)


if generated.ndim != 4:
    raise ValueError(
        f"Expected generated_hr.npy to have 4 dimensions "
        f"(samples, variables, latitude, longitude), "
        f"but got shape {generated.shape}"
    )


# ============================================================
# MEAN OVER ALL GENERATED SAMPLES
# ============================================================

gen_mean = generated.mean(axis=0)

print("Mean shape:", gen_mean.shape)


# ============================================================
# CHECK NUMBER OF VARIABLES
# ============================================================

if gen_mean.shape[0] != len(VARIABLES):
    raise ValueError(
        f"Number of variables in data = {gen_mean.shape[0]}, "
        f"but VARIABLES list contains {len(VARIABLES)} names."
    )


# ============================================================
# GEOGRAPHIC COORDINATES
# ============================================================
#
# IMPORTANT:
#
# Your generated array appears to represent:
#
# Latitude  : 0°N to 50°N
# Longitude : 0°E to 150°E
#
# Previously we used:
# Longitude = -40° to 110°
#
# That shifted the actual geographical features by 40°.
#
# We therefore use the actual coordinate range here.
# ============================================================

n_lat = gen_mean.shape[1]
n_lon = gen_mean.shape[2]

lat = np.linspace(0, 50, n_lat)

lon = np.linspace(0, 150, n_lon)


print("\nGeographical grid:")
print(f"Latitude  : {lat.min()}° to {lat.max()}°")
print(f"Longitude : {lon.min()}° to {lon.max()}°")
print(f"Grid size : {n_lat} × {n_lon}")


# ============================================================
# PLOT EACH VARIABLE
# ============================================================

print("\nCreating figures...")


for i, var in enumerate(VARIABLES):

    image = gen_mean[i]

    plt.figure(figsize=(10, 6))

    plt.imshow(
        image,
        cmap="viridis",
        origin="lower",
        extent=[
            lon.min(),
            lon.max(),
            lat.min(),
            lat.max()
        ],
        aspect="auto"
    )

    plt.title(
        f"{var}\n(Average of {generated.shape[0]} Samples)",
        fontsize=15
    )

    plt.xlabel("Longitude (°E)")
    plt.ylabel("Latitude (°N)")

    plt.colorbar(label=var)

    plt.tight_layout()

    filename = f"{var.replace(' ', '_').lower()}.png"

    plt.savefig(
        os.path.join(SAVE_DIR, filename),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {filename}")


print("\nDone!")
print(f"Images saved in: {SAVE_DIR}")