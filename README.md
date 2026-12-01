# Spatial Climate Downscaling Using GANs (PyTorch)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Model-GAN%20Super--Resolution-0A66C2)
![Domain](https://img.shields.io/badge/Domain-Climate%20%26%20Weather%20Data-2E8B57)

A deep learning project implementing a **Generative Adversarial Network (GAN)** in **PyTorch** for spatial climate downscaling of coarse meteorological grids (ERA5 / GRIB atmospheric data) into high-resolution spatial fields over **India**.

## Overview
Numerical climate models require heavy computational resources to produce fine spatial grids. This pipeline trains a super-resolution GAN to learn spatial mappings from coarse atmospheric grids to high-resolution target grids, preserving fine-scale spatial patterns and gradients.

## Project Structure
```text
climate-downscaling-gan/
├── models/                  # Generator and Discriminator PyTorch architectures
├── Scripts/                 # Data extraction and preprocessing utilities
├── results/                 # Generated spatial downscaling maps and evaluation plots
├── config.py                # Hyperparameters, paths, and model configuration
├── train_global_gan.py      # GAN training loop (adversarial + pixel/content loss)
├── evaluate_global_gan.py   # Quantitative evaluation metrics on validation/test grids
├── test_global_gan.py       # Inference script for generating high-resolution predictions
├── visualize_results.py     # Side-by-side spatial map plotting and visual comparison
└── requirements.txt         # Python dependencies
