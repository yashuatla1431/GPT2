# GPT-2 (124M) — Training From Scratch on FineWeb-Edu

This repository contains my full implementation of a GPT-2 (124M) language model, trained completely from scratch on the FineWeb-Edu dataset. Every part of the model — the tokenizer usage, dataloader, transformer blocks, attention, MLP, training loop, evaluation, and distributed setup — has been written line by line, without relying on high-level frameworks or code assistants.

This project started from the basics (“what even is a neuron?”) and ended in building, training, and benchmarking a full GPT-2 architecture. The repo captures that journey.

---

## What’s Included

### Model Code
- Full GPT-2 implementation (124M parameters)
- Causal self-attention using FlashAttention (PyTorch scaled dot-product attention)
- GELU-tanh MLP with correct GPT-2 initialization scaling
- Weight-tied token embeddings and LM head
- AdamW optimizer (fused when supported)
- Cosine learning rate schedule with warmup

### Training
- Full custom training loop with:
  - DistributedDataParallel (DDP)
  - Gradient accumulation
  - Mixed precision (TF32 / BF16)
  - Token throughput tracking
  - Validation loss logging
  - Checkpointing system

### Dataset
- Script to download and preprocess **FineWeb-Edu** into ~10B tokens
- Efficient NumPy token shards (`.npy`)
- Custom streaming dataloader that handles sharded dataset

### Evaluation
- HellaSwag completion-style benchmark
- Log-likelihood comparison across 4 candidates
- Text generation previews during training

---

## Results (1 Epoch on 8×A100)

- **Min Train Loss:** ~3.14  
- **Min Validation Loss:** ~3.36  
- **Best HellaSwag Normalized Accuracy:** ~0.277  

These results are close to the original GPT-2 baseline for similar training budgets. More epochs and tuning can continue to improve performance.

---

### Installation

- pip install -r requirements.txt

---

### Training

- Prepare the FineWeb-Edu dataset:
- python fineweb.py
- Run distributed training with 8 GPUs:
```
env NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=eth0
torchrun --standalone --nproc_per_node=8 gpt2_train.py
```
- Training will automatically:
- save checkpoints
- compute validation loss
- run HellaSwag evaluations
- print sample generations

