import torch
import torch.nn as nn


class Discriminator(nn.Module):

    def __init__(self, in_channels=9, features=[64, 128, 256, 512]):
        super().__init__()

        layers = []

        channels = in_channels

        for feature in features:

            layers.append(
                nn.Conv2d(
                    channels,
                    feature,
                    kernel_size=4,
                    stride=2,
                    padding=1
                )
            )

            if feature != features[0]:
                layers.append(nn.BatchNorm2d(feature))

            layers.append(nn.LeakyReLU(0.2, inplace=True))

            channels = feature

        layers.append(
            nn.Conv2d(
                channels,
                1,
                kernel_size=4,
                stride=1,
                padding=1
            )
        )

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)