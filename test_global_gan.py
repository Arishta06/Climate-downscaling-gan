import os
import numpy as np
import torch

from models.dataset import ClimateDataset
from models.generator import Generator

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")


# Paths
CHECKPOINT = "checkpoints/generator_epoch_80.pth"

DATASET_PATH = "Processed_Data/Dataset.npz"

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# Dataset
dataset = ClimateDataset(DATASET_PATH)
print(f"Number of samples: {len(dataset)}")
# Load latitude and longitude from Dataset.npz
data = np.load(DATASET_PATH)

latitudes = data["latitudes"]
longitudes = data["longitudes"]

# Region of Interest
LAT_MIN = 0
LAT_MAX = 50

lat_idx = np.where(
    (latitudes >= LAT_MIN) &
    (latitudes <= LAT_MAX)
)[0]

# 40°W (320°E) to 110°E
lon_idx = np.where(
    (longitudes >= 320) |
    (longitudes <= 110)
)[0]


# Load Generator
generator = Generator().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE
)

generator.load_state_dict(
    checkpoint["model_state_dict"]
)

generator.eval()

print("Generator loaded successfully!")

# Generate HR outputs
generated_hr = []
ground_truth = []

with torch.no_grad():

    for i in range(len(dataset)):

        lr, hr = dataset[i]

        lr = lr.unsqueeze(0).to(DEVICE)

        fake_hr = generator(lr)

        generated_hr.append(
            fake_hr.squeeze(0).cpu().numpy()
        )

        ground_truth.append(
            hr.numpy()
        )

        print(f"Processed sample {i+1}/{len(dataset)}")


# Convert to NumPy arrays
generated_hr = np.stack(generated_hr)
ground_truth = np.stack(ground_truth)

# Crop to 0°–50°N and 40°W–110°E

generated_hr = generated_hr[:, :, lat_idx, :]
generated_hr = generated_hr[:, :, :, lon_idx]

ground_truth = ground_truth[:, :, lat_idx, :]
ground_truth = ground_truth[:, :, :, lon_idx]

print("\nOutput Shapes")
print("Generated :", generated_hr.shape)
print("Ground Truth :", ground_truth.shape)


# Save outputs
np.save(
    os.path.join(OUTPUT_DIR, "generated_hr.npy"),
    generated_hr
)

np.save(
    os.path.join(OUTPUT_DIR, "ground_truth.npy"),
    ground_truth
)

print("\nGenerated data saved to:")
print(os.path.join(OUTPUT_DIR, "generated_hr.npy"))

print("\nGround truth saved to:")
print(os.path.join(OUTPUT_DIR, "ground_truth.npy"))

print("\nTesting completed successfully!")