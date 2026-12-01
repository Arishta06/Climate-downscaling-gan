import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch

from models.generator import Generator

model = Generator()

x = torch.randn(1, 9, 181, 360)

with torch.no_grad():

    y = model(x)

print("Input :", x.shape)

print("Output:", y.shape)