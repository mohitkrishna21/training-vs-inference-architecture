# Training vs Inference Architecture Divergence

This project analyzes why a single accelerator cannot efficiently handle both:

- Large-scale LLM Training
- Latency-sensitive LLM Inference

## Method

We build a unified accelerator performance model inspired by:

- Megatron-LM (Training Parallelism)
- DeepSpeed (ZeRO Memory Partitioning)
- vLLM (PagedAttention Inference)
- llama.cpp (Quantized Inference)

We simulate both workloads and show architectural divergence.

## Run Experiments

Results saved in `results/`

## Key Finding

Training is compute-bound.  
Inference is memory-bound.  

Unified hardware cannot optimize both simultaneously.