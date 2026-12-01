# Climate Downscaling Using GANs

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Model-GAN%20Super--Resolution-0A66C2)
![Domain](https://img.shields.io/badge/Domain-Climate%20%26%20Weather%20Data-2E8B57)

A deep learning project implementing a **Generative Adversarial Network (GAN)** in **PyTorch** for spatial climate downscaling of coarse meteorological grids (ERA5 / GRIB atmospheric data) into high-resolution spatial fields over **India**.

## Overview
Numerical climate models require heavy computational resources to produce fine spatial grids. This pipeline trains a super-resolution GAN to learn spatial mappings from coarse atmospheric grids to high-resolution target grids, preserving fine-scale spatial patterns and gradients.

## Project Structure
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

## **Key Features**
1. Super-Resolution GAN Pipeline: Pairs generator and discriminator networks in PyTorch to reconstruct finer spatial detail from coarse inputs.

2. Modular Training & Evaluation: Separates configuration (config.py), training (train_global_gan.py), validation/evaluation (evaluate_global_gan.py), and inference (test_global_gan.py).

3. Spatial Visualization: Generates side-by-side maps and plots (visualize_results.py) to inspect downscaled atmospheric fields.

## **Tech Stack**
Language: Python
Deep Learning: PyTorch
Data & Scientific Computing: NumPy, SciPy, Pandas (plus GRIB/NetCDF/array tools as used in Scripts/)
Visualization: Matplotlib

## **Dataset & Weights Notes**
Large ERA5/GRIB datasets and trained model weights exceeding GitHub's 25 MB upload limit are excluded from the repository. Place your local data files in the expected paths and adjust settings in config.py before running.

## **Quick Start**
1. **Clone the Repository**
    git clone [https://github.com/Arishta06/climate-downscaling-gan.git](https://github.com/Arishta06/climate-downscaling-gan.git)
    cd climate-downscaling-gan

2. **Install Dependencies**
    ```Bash
    pip install -r requirements.txt

3. **Run Training, Evaluation, and Visualization**
    ```Bash
    python train_global_gan.py
    python evaluate_global_gan.py
    python test_global_gan.py
    python visualize_results.py


Developed by Arishta Jaiswal (Arishta06) as part of a PyTorch climate and machine learning portfolio.
