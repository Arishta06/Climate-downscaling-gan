import geopandas as gpd
import matplotlib.pyplot as plt

# Read shapefile
shapefile = gpd.read_file(
    "Data/Shapefiles/India_State/fwdindiastateshapefile.zip"
)

print(shapefile.head())
print(shapefile.crs)

fig, ax = plt.subplots(figsize=(8,8))

shapefile.boundary.plot(
    ax=ax,
    color="black",
    linewidth=0.8
)

ax.set_title("India State Boundaries")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.grid(True)

plt.show()