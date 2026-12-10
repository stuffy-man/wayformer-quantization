# Wayformer Inference Optimization: Speculative Decoding Analysis, PTQ & QAT

Engineering study from the **Yandex Education StudCamp on Computer Vision & Autonomous Driving** (Fall 2025).

## Project Arc & Key Architectural Finding

1. **Week 1 — Speculative Decoding Feasibility:** we implemented a working speculative decoding draft/target prototype for autoregressive language models (`src/speculative_llm.py`) and benchmarked open-source motion-forecasting checkpoints for **Wayformer**.
2. **Why Speculative Decoding Does Not Apply to Wayformer:** inspecting the architecture and checkpoint confirmed that Wayformer's scene decoder predicts all $K$ trajectory modes and $T$ future waypoints **in parallel** via learned latent queries (non-autoregressive). Without sequential token decoding, speculative drafting offers no speedup.
3. **Week 2 — Pivot to Quantization (Dynamic INT8 PTQ & QAT):** we reconfigured the inference pipeline to benchmark **Dynamic INT8 Post-Training Quantization** and **Quantization-Aware Training (QAT)** for memory footprint, latency, and trajectory error (`ADE` / `FDE`).

## Benchmark Results (StudCamp Open-Source Wayformer Checkpoint)

Logged directly from our StudCamp evaluation runs on the Wayformer checkpoint:

| Model Variant | Checkpoint Size | Eval Runtime | ADE | FDE | Trade-off |
| --- | --- | --- | --- | --- | --- |
| Original FP32 | `30.26 MB` | `109.68 s` | `1.157` | `3.404` | Baseline |
| Dynamic INT8 PTQ | `18.33 MB` | `86.55 s` | `1.393` | `3.757` | `1.65x` smaller, `1.27x` faster, `+0.236` ADE |

In follow-up **QAT** experiments (fine-tuning with fake-quantization Straight-Through Estimators), keeping the same `18.33 MB` compressed footprint recovered the post-training quantization drop in `ADE` and `FDE`.

| Original FP32 (`30.26 MB`, `109.68s`) | Dynamic INT8 PTQ (`18.33 MB`, `86.55s`) |
| --- | --- |
| ![Wayformer FP32](assets/wayformer_fp32.jpg) | ![Wayformer Dynamic INT8](assets/wayformer_dynamic_int8.jpg) |

## Repository Structure

```text
src/
  speculative_llm.py     # Week 1: Leviathan et al. (2023) speculative decoding prototype
  trajectory_metrics.py  # minADE, minFDE, MissRate, serialized size & latency profilers
  wayformer_quant.py     # Compact Wayformer-style model + Dynamic INT8 PTQ + STE QAT wrapper
assets/                  # Real trajectory plots & eval logs from the StudCamp runs
run_demo.py              # Standalone CPU demo running both speculative decoding and quantization
```

## Quick Start

```bash
pip install -r requirements.txt
python run_demo.py
```

## Team & Attribution

Built during the **Yandex Education StudCamp (Computer Vision & Autonomous Driving)** by Denis Naumov (ITMO, AI360: ML Native), Natalia Sklyar (HSE), and Kira Kazantseva (HSE).
