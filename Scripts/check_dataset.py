from pathlib import Path
import pandas as pd

CSV_FILE = Path(r"C:\Users\arish\OneDrive\Desktop\Climate_downscaling_GAN\Data\Processed\2026-07-10.csv")

print("Reading CSV...")

df = pd.read_csv(CSV_FILE)

print("\nShape")
print(df.shape)

print("\nColumns")
print(df.columns.tolist())

print("\nDuplicate rows")
print(df.duplicated(subset=["time", "latitude", "longitude"]).sum())

print("\nUnique times")
print(df["time"].nunique())

print("\nUnique latitudes")
print(df["latitude"].nunique())

print("\nUnique longitudes")
print(df["longitude"].nunique())

print("\nLongitude range")
print("Minimum longitude:", df["longitude"].min())
print("Maximum longitude:", df["longitude"].max())

print("\nLatitude range")
print("Minimum latitude:", df["latitude"].min())
print("Maximum latitude:", df["latitude"].max())

print("\nFirst 20 longitude values")
print(sorted(df["longitude"].unique())[:20])

print("\nLast 20 longitude values")
print(sorted(df["longitude"].unique())[-20:])

print("\nFirst 20 latitude values")
print(sorted(df["latitude"].unique())[:20])

print("\nLast 20 latitude values")
print(sorted(df["latitude"].unique())[-20:])

print("\nFirst five rows")
print(df.head())