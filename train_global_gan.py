import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.dataset import ClimateDataset
from models.generator import Generator
from models.discriminator import Discriminator

#device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

os.makedirs("checkpoints", exist_ok=True)

#hyperparameters
BATCH_SIZE = 1
LEARNING_RATE = 0.00025
START_EPOCH = 59
EPOCHS = 80
LAMBDA_L1 = 100

#dataset
dataset = ClimateDataset(
    "Processed_Data/Dataset.npz"
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

#models
generator = Generator().to(DEVICE)
generator_checkpoint = torch.load(
    "checkpoints/generator_epoch_59.pth",
    map_location=DEVICE
)
generator.load_state_dict(
    generator_checkpoint["model_state_dict"]
)

discriminator = Discriminator().to(DEVICE)
discriminator_checkpoint = torch.load(
    "checkpoints/discriminator_epoch_59.pth",
    map_location=DEVICE
)
discriminator.load_state_dict(
    discriminator_checkpoint["model_state_dict"]
)


#loss functions
adv_loss = nn.BCEWithLogitsLoss()
l1_loss = nn.L1Loss()

#optimizers
opt_g = torch.optim.Adam(
    generator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)
opt_d = torch.optim.Adam(
    discriminator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)
opt_g.load_state_dict(
    generator_checkpoint["optimizer_state_dict"]
)
opt_d.load_state_dict(
    discriminator_checkpoint["optimizer_state_dict"]
)

#Discriminator training
for epoch in range(START_EPOCH, EPOCHS):

    generator.train()
    discriminator.train()

    epoch_d_loss = 0.0
    epoch_g_loss = 0.0
    epoch_gan_loss = 0.0
    epoch_l1_loss = 0.0

    for lr, hr in loader:

        lr = lr.to(DEVICE)
        hr = hr.to(DEVICE)

        # Generate fake HR
        fake_hr = generator(lr)

        # Train Discriminator
        real_pred = discriminator(hr)
        fake_pred = discriminator(fake_hr.detach())

        real_labels = torch.ones_like(real_pred)
        fake_labels = torch.zeros_like(fake_pred)

        loss_real = adv_loss(real_pred, real_labels)
        loss_fake = adv_loss(fake_pred, fake_labels)

        d_loss = (loss_real + loss_fake) / 2

        opt_d.zero_grad()
        d_loss.backward()
        opt_d.step()

        # Train Generator
        fake_pred = discriminator(fake_hr)

        gan_loss = adv_loss(
            fake_pred,
            torch.ones_like(fake_pred)
        )

        reconstruction_loss = l1_loss(
            fake_hr,
            hr
        )

        g_loss = gan_loss + LAMBDA_L1 * reconstruction_loss

        opt_g.zero_grad()

        g_loss.backward()

        opt_g.step()
        epoch_d_loss += d_loss.item()
        epoch_g_loss += g_loss.item()
        epoch_gan_loss += gan_loss.item()
        epoch_l1_loss += reconstruction_loss.item()

    epoch_d_loss /= len(loader)
    epoch_g_loss /= len(loader)
    epoch_gan_loss /= len(loader)
    epoch_l1_loss /= len(loader)
    # Print and save every 5 epochs
    if (epoch + 1) % 1 == 0:

        print(
            f"\nEpoch [{epoch+1}/{EPOCHS}]"
            f"\nD Loss   : {epoch_d_loss:.4f}"
            f"\nG Loss   : {epoch_g_loss:.4f}"
            f"\nGAN Loss : {epoch_gan_loss:.4f}"
            f"\nL1 Loss  : {epoch_l1_loss:.4f}\n"
        )
        #save checkpoints
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": generator.state_dict(),
                "optimizer_state_dict": opt_g.state_dict(),
            },
            f"checkpoints/generator_epoch_{epoch+1}.pth"
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": discriminator.state_dict(),
                "optimizer_state_dict": opt_d.state_dict(),
            },
            f"checkpoints/discriminator_epoch_{epoch+1}.pth"
        )

print("\nTraining completed successfully!")