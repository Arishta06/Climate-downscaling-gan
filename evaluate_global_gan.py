import os
import numpy as np

# Paths
RESULTS_DIR = "results"

generated_path = os.path.join(RESULTS_DIR, "generated_hr.npy")
ground_truth_path = os.path.join(RESULTS_DIR, "ground_truth.npy")


# Variable names
VARIABLES = [
    "temperature",
    "u_wind",
    "v_wind",
    "cape",
    "surface_pressure",
    "total_precipitation",
    "mean_evaporation_rate",
    "specific_humidity",
    "relative_humidity"
]


# Load arrays
print("Loading generated data...")

generated = np.load(generated_path)
ground_truth = np.load(ground_truth_path)

print("Generated shape    :", generated.shape)
print("Ground Truth shape :", ground_truth.shape)


# Overall Metrics
mae = np.mean(np.abs(generated - ground_truth))

mse = np.mean((generated - ground_truth) ** 2)

rmse = np.sqrt(mse)


print("Overall Evaluation Metrics")

print(f"MAE  : {mae:.6f}")
print(f"MSE  : {mse:.6f}")
print(f"RMSE : {rmse:.6f}")


# Per-variable metrics
print("Per Variable Metrics")

for i, var in enumerate(VARIABLES):

    pred = generated[:, i, :, :]
    true = ground_truth[:, i, :, :]

    mae_var = np.mean(np.abs(pred - true))
    mse_var = np.mean((pred - true) ** 2)
    rmse_var = np.sqrt(mse_var)

    print(f"\n{var}")

    print(f" MAE  : {mae_var:.6f}")
    print(f" MSE  : {mse_var:.6f}")
    print(f" RMSE : {rmse_var:.6f}")

print("\nEvaluation completed successfully!")