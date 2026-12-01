import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(channels, channels, 3, padding=1),

            nn.BatchNorm2d(channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(channels, channels, 3, padding=1),

            nn.BatchNorm2d(channels)

        )

    def forward(self, x):

        return x + self.block(x)


class Generator(nn.Module):

    def __init__(self,
                 in_channels=9,
                 out_channels=9,
                 features=64,
                 num_blocks=8):

        super().__init__()

        self.initial = nn.Sequential(

            nn.Conv2d(
                in_channels,
                features,
                kernel_size=9,
                padding=4
            ),

            nn.ReLU(inplace=True)

        )

        self.residuals = nn.Sequential(

            *[
                ResidualBlock(features)
                for _ in range(num_blocks)
            ]

        )

        self.after_residual = nn.Sequential(

            nn.Conv2d(
                features,
                features,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(features)

        )

        self.refine = nn.Sequential(

            nn.Conv2d(
                features,
                features,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                features,
                out_channels,
                kernel_size=9,
                padding=4
            )

        )

    def forward(self, x):

        x1 = self.initial(x)

        x2 = self.residuals(x1)

        x2 = self.after_residual(x2)

        x = x1 + x2

        x = F.interpolate(
            x,
            size=(721, 1440),
            mode="bilinear",
            align_corners=False
        )

        x = self.refine(x)

        return x