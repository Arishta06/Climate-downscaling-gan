import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from torch.utils.data import DataLoader
from models.dataset import ClimateDataset

DATASET = r"C:\Users\arish\OneDrive\Desktop\Climate_downscaling_GAN\Data\Processed\dataset.npz"

dataset = ClimateDataset(DATASET)

print("\nNumber of samples:", len(dataset))

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False
)

print("\nChecking batches...\n")

for i, (lr, hr) in enumerate(loader):

    print(f"Batch {i+1}")

    print("LR :", lr.shape)

    print("HR :", hr.shape)

    if i == 2:
        break