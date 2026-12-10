"""Run local CPU benchmarks: LLM speculative decoding + Wayformer FP32 vs Dynamic INT8 vs QAT."""

import torch
import torch.nn as nn

from src.speculative_llm import TinyCausalLM, speculative_decode_step
from src.wayformer_quant import CompactWayformer, apply_dynamic_int8_ptq, wrap_for_qat
from src.trajectory_metrics import compute_min_ade_fde, model_size_mb, benchmark_inference


def demo_speculative_decoding() -> None:
    torch.manual_seed(42)
    target = TinyCausalLM(vocab_size=64, d_model=64, n_layers=3).eval()
    draft = TinyCausalLM(vocab_size=64, d_model=32, n_layers=1).eval()
    prefix = torch.tensor([[1, 5, 9, 12]])
    out, accepted = speculative_decode_step(draft, target, prefix, gamma=4)
    print(f"[1/2] LLM Speculative Decoding step -> input len {prefix.size(1)}, output len {out.size(1)}, draft accepted: {accepted}/4")


def demo_wayformer_quantization() -> None:
    torch.manual_seed(42)
    batch, n_agents, n_map, future_steps = 16, 20, 32, 30
    agents = torch.randn(batch, n_agents, 6)
    road_map = torch.randn(batch, n_map, 4)

    # Synthetic smooth constant-velocity ground truth for local sanity benchmark
    vel = agents[:, 0, 2:4].unsqueeze(1) * 0.25
    t = torch.arange(1, future_steps + 1, dtype=torch.float32).view(1, future_steps, 1)
    gt = vel * t

    fp32_model = CompactWayformer(d_model=128, n_enc_layers=3, num_modes=6, future_steps=future_steps)
    opt = torch.optim.Adam(fp32_model.parameters(), lr=3e-3)
    for _ in range(35):
        opt.zero_grad()
        pred = fp32_model(agents, road_map)
        loss = ((pred - gt.unsqueeze(1)) ** 2).mean(dim=(2, 3)).min(dim=1).values.mean()
        loss.backward()
        opt.step()

    # Dynamic INT8 PTQ
    int8_model = apply_dynamic_int8_ptq(fp32_model)

    # Short QAT fine-tune with Straight-Through Estimator
    qat_model = wrap_for_qat(fp32_model)
    qat_opt = torch.optim.Adam(qat_model.parameters(), lr=1e-3)
    for _ in range(20):
        qat_opt.zero_grad()
        pred = qat_model(agents, road_map)
        loss = ((pred - gt.unsqueeze(1)) ** 2).mean(dim=(2, 3)).min(dim=1).values.mean()
        loss.backward()
        qat_opt.step()

    print("[2/2] CompactWayformer local benchmark:")
    for label, mdl in [("FP32", fp32_model), ("Dynamic INT8 PTQ", int8_model), ("QAT (FakeQuant)", qat_model)]:
        mdl.eval()
        with torch.no_grad():
            metrics = compute_min_ade_fde(mdl(agents, road_map), gt)
        size = model_size_mb(mdl)
        ms = benchmark_inference(mdl, (agents, road_map), n_warmup=3, n_runs=15)
        print(
            f"      {label:18s} | size: {size:5.2f} MB | latency: {ms:6.2f} ms | "
            f"minADE: {metrics['minADE']:.3f} | minFDE: {metrics['minFDE']:.3f}"
        )


if __name__ == "__main__":
    demo_speculative_decoding()
    demo_wayformer_quantization()
