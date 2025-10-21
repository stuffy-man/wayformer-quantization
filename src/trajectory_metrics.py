"""Trajectory prediction metrics (minADE, minFDE, MissRate) and model profilers."""

import io
import time
from typing import Dict, Tuple
import torch
import torch.nn as nn


def compute_min_ade_fde(
    pred_trajs: torch.Tensor,
    gt_traj: torch.Tensor,
    miss_threshold_m: float = 2.0,
) -> Dict[str, float]:
    """Compute multi-modal minADE, minFDE, and MissRate.

    Args:
        pred_trajs: (B, K, T, 2) predicted K trajectory modes over T future steps
        gt_traj:    (B, T, 2) ground-truth ego trajectory
    """
    diff = pred_trajs - gt_traj.unsqueeze(1)  # (B, K, T, 2)
    l2 = torch.linalg.norm(diff, dim=-1)      # (B, K, T)
    ade_per_mode = l2.mean(dim=-1)            # (B, K)
    fde_per_mode = l2[:, :, -1]               # (B, K)

    best_idx = fde_per_mode.argmin(dim=-1)    # (B,)
    batch_idx = torch.arange(pred_trajs.size(0), device=pred_trajs.device)
    min_ade = ade_per_mode[batch_idx, best_idx].mean().item()
    min_fde = fde_per_mode[batch_idx, best_idx].mean().item()
    miss_rate = (fde_per_mode[batch_idx, best_idx] > miss_threshold_m).float().mean().item()
    return {"minADE": min_ade, "minFDE": min_fde, "MissRate": miss_rate}


def model_size_mb(model: nn.Module) -> float:
    """Measure serialized state_dict size in megabytes."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / (1024 * 1024)


@torch.no_grad()
def benchmark_inference(
    model: nn.Module,
    sample_inputs: Tuple[torch.Tensor, ...],
    n_warmup: int = 5,
    n_runs: int = 30,
) -> float:
    """Return average forward latency in milliseconds."""
    model.eval()
    for _ in range(n_warmup):
        _ = model(*sample_inputs)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = model(*sample_inputs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    return elapsed_ms
