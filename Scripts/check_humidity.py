import pandas as pd

CSV_FILE = r"C:\Users\arish\OneDrive\Desktop\Climate_downscaling_GAN\Data\Processed\2026-07-10.csv"

df = pd.read_csv(CSV_FILE)

print("Specific Humidity")
print(df["specific_humidity"].describe())

print("\nRelative Humidity")
print(df["relative_humidity"].describe())

print("\nNaN count")
print(df[["specific_humidity", "relative_humidity"]].isna().sum())

print("\nFirst 10 values")
print(df[["specific_humidity", "relative_humidity"]].head(10))