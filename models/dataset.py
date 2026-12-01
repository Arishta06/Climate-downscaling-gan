import numpy as np
import torch
from torch.utils.data import Dataset


class ClimateDataset(Dataset):

    def __init__(self, dataset_path):

        print("Loading dataset...")

        data = np.load(dataset_path)

        self.lr = data["lr"].astype(np.float32)
        self.hr = data["hr"].astype(np.float32)

        print("Dataset loaded successfully.\n")

        print(f"LR shape : {self.lr.shape}")
        print(f"HR shape : {self.hr.shape}")


    def __len__(self):

        return len(self.lr)

    def __getitem__(self, index):

        lr = torch.from_numpy(self.lr[index])
        hr = torch.from_numpy(self.hr[index])

        return lr, hr