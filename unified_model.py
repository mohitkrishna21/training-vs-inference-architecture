# =====================================
# Unified Accelerator Architecture Model
# =====================================

class UnifiedAccelerator:

    def __init__(self, peak_compute_tflops, memory_bandwidth_tb, memory_capacity_gb, sram_gb, interconnect_gb):
        self.peak_compute = peak_compute_tflops * 1e12
        self.memory_bandwidth = memory_bandwidth_tb * 1e12
        self.memory_capacity = memory_capacity_gb
        self.sram = sram_gb
        self.interconnect = interconnect_gb * 1e9

    def training_step_time(self, flops):
        return flops / self.peak_compute

    def inference_token_time(self, flops_per_token, kv_cache_bytes):
        compute_time = flops_per_token / self.peak_compute
        memory_time = kv_cache_bytes / self.memory_bandwidth
        return max(compute_time, memory_time)

    def compute_utilization(self, required_compute, time):
        return (required_compute / time) / self.peak_compute