# =====================================
# Workload Configuration
# =====================================

# Model parameters (Mistral-7B style)
params = 7e9

# Training workload
batch_size = 512
sequence_length = 2048

training_flops_per_token = 6 * params
tokens_per_step = batch_size * sequence_length
total_training_flops = training_flops_per_token * tokens_per_step

# Inference workload
inference_flops_per_token = 2 * params

# KV Cache
num_layers = 32
hidden_size = 4096
bytes_per_element = 2

kv_per_token_bytes = 2 * num_layers * hidden_size * bytes_per_element
kv_total_bytes = kv_per_token_bytes * sequence_length