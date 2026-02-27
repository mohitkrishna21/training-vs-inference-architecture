# =====================================
# Unified Architecture Experiments
# =====================================

import csv
from unified_model import UnifiedAccelerator
from workload_config import total_training_flops, inference_flops_per_token, kv_total_bytes

compute_options = [100, 200, 400, 800]
memory_options = [0.5, 1.0, 2.0]

results = []

for c in compute_options:
    for m in memory_options:
        acc = UnifiedAccelerator(c, m, 80, 4, 600)

        train_time = acc.training_step_time(total_training_flops)
        infer_time = acc.inference_token_time(inference_flops_per_token, kv_total_bytes)

        results.append((c, m, train_time, infer_time))

        print(f"Compute={c} TFLOPs | Mem={m} TB/s | Train={train_time:.2f}s | Infer={infer_time:.6f}s")

# Save results to CSV
with open("results/results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Compute_TFLOPs", "Memory_TBps", "Training_Time_s", "Inference_Time_s"])
    writer.writerows(results)

print("Results saved to results/results.csv")