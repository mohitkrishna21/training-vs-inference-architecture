# =====================================
# Plot Results
# =====================================

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/results.csv")

plt.figure()

for mem in df["Memory_TBps"].unique():
    subset = df[df["Memory_TBps"] == mem]
    plt.plot(subset["Compute_TFLOPs"], subset["Training_Time_s"], label=f"Train (Mem={mem}TB/s)")

plt.xlabel("Compute (TFLOPs)")
plt.ylabel("Training Time (s)")
plt.title("Training Time vs Compute")
plt.legend()
plt.savefig("results/training_plot.png")

plt.figure()

for mem in df["Memory_TBps"].unique():
    subset = df[df["Memory_TBps"] == mem]
    plt.plot(subset["Compute_TFLOPs"], subset["Inference_Time_s"], label=f"Infer (Mem={mem}TB/s)")

plt.xlabel("Compute (TFLOPs)")
plt.ylabel("Inference Time (s)")
plt.title("Inference Time vs Compute")
plt.legend()
plt.savefig("results/inference_plot.png")

print("Plots saved in results/")