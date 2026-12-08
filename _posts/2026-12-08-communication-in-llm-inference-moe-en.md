---
layout: blog_post
title: Parallelism Strategies and Communication Details for MoE in LLM Inference
date: 2026-12-08 10:00:00 +0800
description: >-
  An overview of MoE memory footprints in 2026 open-source LLMs, NVIDIA NVLink
  interconnect specifications, and Expert Parallelism communication patterns
  (All-Gather + Reduce-Scatter vs. All-to-All).
tags: ["MoE", "LLM inference", "expert parallelism", "communication", "all2all", "agrs"]
---

## Current Landscape of MoE in Large Language Models

Modern large language models widely adopt the Mixture-of-Experts (MoE) architecture, characterized by a large total number of experts with only a small fraction activated per token. Taking several representative open-source models from 2026 as examples, the parameter sizes and memory footprints of their routed MoE experts are listed below:

| Family | Model | MoE Layers | Routed Experts (`top_k`) | Dimensions (`H_in × D_moe`) | Per-Expert BF16 / FP8 | Per-Layer Routed BF16 | Routed Params | **Routed BF16 Memory** | **Routed FP8 Memory** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek** | **DeepSeek-V4.1-Flash** | 40 | 384 (6) | 5120 × 2304 | 67.5 / 33.75 MiB | 25.31 GiB | 543.6 B | **1012.5 GiB** | **506.25 GiB** |
| **Kimi** | **Kimi-K3.1 Pro** *(Latent)* | 92 | 896 (16) | 3584 × 3072 | 63.0 / 31.5 MiB | 55.13 GiB | 2722.7 B | **5071.5 GiB** | **2535.75 GiB** |
| **MiniMax** | **MiniMax-M3.1-Flash** | 57 | 128 (4) | 6144 × 3072 | 108.0 / 54.0 MiB | 13.50 GiB | 413.1 B | **769.5 GiB** | **384.75 GiB** |
| **Qwen** | **Qwen3.5-397B-A17B** | 60 | 512 (10) | 4096 × 1024 | 24.0 / 12.0 MiB | 12.00 GiB | 386.5 B | **720.0 GiB** | **360.0 GiB** |

As the table shows, the memory footprint of MoE weights is massive and must be distributed across multiple GPUs via parallelism strategies. In traditional dense FFN layers, the standard approach is Tensor Parallelism (TP), which shards weights along the FFN intermediate dimension. In an MoE layer, however, TP forces every GPU to hold only a slice of each expert's weights—splitting matrix multiplications into smaller shapes and making token-to-expert computation less efficient.

Consequently, MoE layers typically use a parallelism strategy tailored to their structure—Expert Parallelism (EP): different experts are placed on different GPUs, and tokens are routed to the GPUs hosting their selected experts, as illustrated below:

![Expert Parallel vs Tensor Parallel](/assets/images/blog/moe-comm/ep-vs-tp.png)
*Source: [NVIDIA TensorRT-LLM MoE Performance Guide](https://nvidia.github.io/TensorRT-LLM/latest/developer-guide/moe-perf-guide.html)*

## NVLink

Multi-GPU parallelism introduces inter-GPU communication overhead, whose latency must be evaluated against the underlying interconnect hardware. Below is a reference summary of NVIDIA's NVLink and inter-node scale-out bandwidth across the Hopper (H), Blackwell (B), and Vera Rubin (R) generations:

| Architecture | Representative GPU / System | NVLink Gen | Per-GPU Links | Per-GPU Bidirectional BW | Per-GPU Unidirectional BW | Typical NVLink Domain | Inter-Node Scale-Out BW (Unidirectional) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hopper (H-series)** | H100 / H200 / H20 (SXM) | NVLink 4 | 18 × 50 GB/s | **900 GB/s** | **450 GB/s** | 8 GPUs (intra-HGX node, 7.2 TB/s aggregate) | 400 Gb/s (~50 GB/s, CX-7 NDR) |
| **Blackwell (B-series)** | B200 / GB200 / GB300 | NVLink 5 | 18 × 100 GB/s | **1.8 TB/s** | **900 GB/s** | 8 GPUs (HGX) / **72 GPUs** (NVL72, 130 TB/s aggregate) | 400–800 Gb/s (~50–100 GB/s, CX-7/8) |
| **Vera Rubin (R-series)** | Rubin R200 (Vera Rubin NVL72) | NVLink 6 | 36 × 100 GB/s | **3.6 TB/s** | **1.8 TB/s** | **72 GPUs** (NVL72, 260 TB/s aggregate) | 1.6 Tb/s (~200 GB/s, CX-9) |

Before diving into multi-GPU communication, let's briefly review the single-device MoE forward pass without parallelism:

![MoE single-device data flow](/assets/images/blog/moe-comm/moe-simple.svg)

## EP

Under Expert Parallelism, experts are sharded across GPUs, so each token must be routed to the ranks owning its target experts. There are two common communication patterns:

The first approach is **All-Gather + Reduce-Scatter**: an **All-Gather** first collects tokens from all ranks so that every GPU holds the full set of tokens; each GPU then runs its local experts to produce partial sums, followed by a **Reduce-Scatter** that reduces and scatters the weighted expert outputs back to each token's originating rank.

<details markdown="1">
<summary>Click to expand All-Gather visualization</summary>

![All-Gather communication](/assets/images/blog/moe-comm/all-gather.gif)
*Source: [How To Scale Your Model — Sharded Matrices and How to Multiply Them (Google DeepMind)](https://jax-ml.github.io/scaling-book/sharding/)*

</details>

<details markdown="1">
<summary>Click to expand Reduce-Scatter visualization</summary>

![Reduce-Scatter communication](/assets/images/blog/moe-comm/reduce-scatter.gif)
*Source: [How To Scale Your Model — Sharded Matrices and How to Multiply Them (Google DeepMind)](https://jax-ml.github.io/scaling-book/sharding/)*

</details>

The second approach is **All-to-All**: tokens from each rank are sent directly point-to-point to the ranks holding their selected experts, computed locally, and then returned to their originating ranks. In practice, these two communication phases are called **Dispatch** and **Combine**:

- **Dispatch**: the first All-to-All **before** expert computation, which sends each token to the GPU(s) hosting its routed experts;
- **Combine**: the second All-to-All **after** expert computation, which sends the computed expert outputs back to each token's originating rank and combines them with the router weights.

<details markdown="1">
<summary>Click to expand All-to-All visualization</summary>

![All-to-All communication](/assets/images/blog/moe-comm/all-to-all.gif)
*Source: [How To Scale Your Model — Sharded Matrices and How to Multiply Them (Google DeepMind)](https://jax-ml.github.io/scaling-book/sharding/)*

</details>

Let's estimate the communication volume of both approaches. Assume the local token tensor on each rank has shape `[N, D]`, where `N` is the number of local tokens, `D` is the hidden dimension, and `B` is the element size in bytes (e.g., 2 bytes for BF16, 1 byte for FP8):

### All-Gather + Reduce-Scatter

Taking rank 0 as an example, during the All-Gather stage it sends its local tokens to the other `ep - 1` ranks and receives tokens from those `ep - 1` ranks. Both the send volume and receive volume per rank are `N × D × (ep - 1) × B` (and similarly for the subsequent Reduce-Scatter stage).

### All-to-All

Assuming uniform routing across experts (including local experts), in the typical case where 1 selected expert is local and the remaining `topk - 1` experts reside on remote ranks, both the send volume and receive volume for rank 0 during Dispatch are `N × D × (topk - 1) × B` (and similarly for the subsequent Combine stage).

In summary, the trade-off between the two communication patterns comes down to the relationship between **`ep` and `topk`**: under large-scale Expert Parallelism (`ep >> topk`), All-Gather communication scales linearly with the number of ranks, whereas All-to-All is bounded by `topk` and incurs significantly less communication overhead.
