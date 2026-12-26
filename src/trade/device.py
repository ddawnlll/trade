"""Hardware device selection and GPU benchmarking utilities (ROCm / CUDA / DirectML / CPU)."""

from __future__ import annotations

import os
import time
from typing import Any

import torch


def resolve_device(prefer: str = "auto") -> torch.device:
    """Resolve the best available PyTorch compute device honestly (never fakes GPU).

    Order when ``prefer == "auto"``:
      1. ``cuda`` (covers both NVIDIA CUDA and AMD ROCm / HIP native Windows PyTorch)
      2. ``torch_directml`` privateuseone device (if installed as fallback)
      3. ``cpu``
    """
    req = prefer.strip().lower()
    if req == "cpu":
        return torch.device("cpu")
    if req in ("auto", "gpu", "cuda", "rocm", "hip"):
        if torch.cuda.is_available():
            return torch.device("cuda", 0)
        if req in ("cuda", "rocm", "hip"):
            raise RuntimeError("CUDA/ROCm GPU requested but torch.cuda.is_available() is False.")
    if req in ("auto", "gpu", "dml", "directml"):
        try:
            import torch_directml  # type: ignore[import-not-found]

            return torch_directml.device()
        except Exception as exc:
            if req in ("dml", "directml"):
                raise RuntimeError(f"DirectML requested but unavailable: {exc}") from exc
    return torch.device("cpu")


def get_device_info(device: torch.device | None = None) -> dict[str, Any]:
    """Return structured telemetry about the active PyTorch runtime and GPU."""
    dev = resolve_device("auto") if device is None else device
    hip_ver = getattr(torch.version, "hip", None)
    cuda_ver = getattr(torch.version, "cuda", None)
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_version": cuda_ver,
        "hip_version": hip_ver,
        "device": str(dev),
        "device_type": dev.type,
        "gpu_available": bool(torch.cuda.is_available() or dev.type == "privateuseone"),
        "device_name": "CPU",
        "vram_total_gb": 0.0,
        "cpu_threads": int(os.cpu_count() or 1),
    }
    if dev.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(dev)
        info["device_name"] = torch.cuda.get_device_name(dev)
        info["vram_total_gb"] = round(float(props.total_memory) / (1024.0**3), 2)
    elif dev.type == "privateuseone":
        try:
            import torch_directml  # type: ignore[import-not-found]

            info["device_name"] = str(torch_directml.device_name(0))
        except Exception:
            info["device_name"] = "DirectML GPU"
    return info


def sync_device(device: torch.device) -> None:
    """Synchronize asynchronous GPU kernels before timing."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0**2)
    return 0.0


def benchmark_transformer_step(
    device: torch.device,
    *,
    batch_size: int = 32,
    n_coins: int = 30,
    seq_len: int = 64,
    in_dim: int = 12,
    d_model: int = 64,
    n_heads: int = 4,
    d_ff: int = 256,
    n_layers: int = 3,
    n_warmup: int = 2,
    n_iters: int = 6,
) -> dict[str, Any]:
    """Run real forward+backward Transformer benchmark on ``device`` and return ms/step."""
    torch.manual_seed(20260800)
    layer = torch.nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=n_heads,
        dim_feedforward=d_ff,
        dropout=0.1,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    model = torch.nn.Sequential(
        torch.nn.Linear(in_dim, d_model),
        torch.nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False),
        torch.nn.LayerNorm(d_model),
        torch.nn.Linear(d_model, 4),
    ).to(device)
    x = torch.randn(batch_size * n_coins, seq_len, in_dim, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    reset_peak_memory(device)

    for _ in range(n_warmup):
        opt.zero_grad()
        y = model(x)
        loss = (y**2).mean()
        loss.backward()
        opt.step()
    sync_device(device)

    t0 = time.perf_counter()
    for _ in range(n_iters):
        opt.zero_grad()
        y = model(x)
        loss = (y**2).mean()
        loss.backward()
        opt.step()
    sync_device(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(n_iters, 1)
    return {
        "device": str(device),
        "ms_per_step": round(elapsed_ms, 3),
        "peak_vram_mb": round(peak_memory_mb(device), 2),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }
