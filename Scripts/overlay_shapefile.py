import os
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd


# ============================================================
# PATHS
# ============================================================

RESULTS_DIR = "results"

GENERATED_FILE = os.path.join(
    RESULTS_DIR,
    "generated_hr.npy"
)

SHAPEFILE = os.path.join(
    "Data",
    "Shapefiles",
    "India_State",
    "fwdindiastateshapefile.zip"
)

SAVE_DIR = os.path.join(
    RESULTS_DIR,
    "overlay_visualizations"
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

gen_mean = generated.mean(axis=0)


# ============================================================
# LOAD INDIA SHAPEFILE
# ============================================================

print("\nLoading India shapefile...")

india = gpd.read_file(SHAPEFILE)

print("CRS:", india.crs)
print("Number of states:", len(india))


# ============================================================
# CHECK CRS
# ============================================================

if india.crs is None:
    raise ValueError("Shapefile has no CRS.")

if india.crs.to_epsg() != 4326:
    print("Converting shapefile to EPSG:4326...")
    india = india.to_crs(epsg=4326)


# ============================================================
# GENERATED DATA COORDINATES
# ============================================================

n_lat = gen_mean.shape[1]
n_lon = gen_mean.shape[2]

lat = np.linspace(0, 50, n_lat)
lon = np.linspace(0, 150, n_lon)

extent = [
    lon.min(),
    lon.max(),
    lat.min(),
    lat.max()
]


# ============================================================
# CREATE OVERLAY MAPS
# ============================================================

print("\nCreating overlay maps...")


for i, var in enumerate(VARIABLES):

    image = gen_mean[i]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    # Generated climate field
    im = ax.imshow(
        image,
        cmap="viridis",
        origin="lower",
        extent=extent,
        aspect="auto"
    )

    # India state boundaries
    india.boundary.plot(
        ax=ax,
        color="black",
        linewidth=0.7
    )

    # Keep exact same geographic region
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 50)

    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")

    ax.set_title(
        f"{var}\nGenerated Field + India State Boundaries",
        fontsize=15
    )

    fig.colorbar(
        im,
        ax=ax,
        label=var
    )

    plt.tight_layout()

    filename = (
        f"{var.replace(' ', '_').lower()}_overlay.png"
    )

    plt.savefig(
        os.path.join(
            SAVE_DIR,
            filename
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {filename}")


print("\nDone!")
print(f"Overlay maps saved in:\n{SAVE_DIR}")