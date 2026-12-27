"""Modal infrastructure for Phase 13/14/Looped-10M (L40S, ~$50 total ceiling).

Smoke function verifies: GPU type actually allocated, torch CUDA/ROCm path,
and prints a timing log that the phase reports cite for cost accounting.
Later phases add their own @app.function entries in phase-specific files
reusing this image definition pattern.
"""

from __future__ import annotations

import time

import modal

app = modal.App("trade-phase13-14")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "numpy>=1.26", "pandas>=2.2", "scikit-learn>=1.4")
)


from pathlib import Path as _Path

try:
    _REPO_ROOT = _Path(__file__).resolve().parents[2]
except IndexError:  # inside Modal container __file__ is /root/modal_app.py
    _REPO_ROOT = _Path("/root")
image_src = image.add_local_dir(str(_REPO_ROOT / "src"), remote_path="/root/src")


@app.function(image=image_src, gpu="L40S", timeout=300)
def src_check() -> str:
    import json
    import sys

    sys.path.insert(0, "/root/src")
    import torch

    from trade.signals.looped_transformer import (
        EXPECTED_LOOPED_MH_PARAMS,
        EXPECTED_LOOPED_RL_PARAMS,
        LoopedCrossAssetTradingTransformer,
        count_parameters,
    )

    mh = LoopedCrossAssetTradingTransformer(head_type="multi_horizon")
    mh.assert_expected_params()
    rl = LoopedCrossAssetTradingTransformer(head_type="rl_actor_critic")
    rl.assert_expected_params()
    rl.init_zero_rl_heads()
    # tiny forward sanity on GPU
    dev = torch.device("cuda")
    mh = mh.to(dev).eval()
    x = torch.randn(2, 4, 64, 16, device=dev)
    mask = torch.ones(2, 4, dtype=torch.bool, device=dev)
    lev = torch.tensor([[0.2, 0.2, 0.5], [1.0, 1.0, 0.75]], device=dev)
    with torch.no_grad():
        pred, aux = mh.forward_mh(x, mask, lev, loop_drop_p=0.0)
    out = {
        "mh_params": count_parameters(mh.cpu()),
        "mh_expected": EXPECTED_LOOPED_MH_PARAMS,
        "rl_params": count_parameters(rl),
        "rl_expected": EXPECTED_LOOPED_RL_PARAMS,
        "pred_shape": list(pred.shape),
        "aux_shape": list(aux.shape),
        "device": torch.cuda.get_device_name(0),
    }
    return json.dumps(out)


@app.function(image=image, gpu="L40S", timeout=600)
def gpu_smoke() -> str:
    import json
    import torch

    info: dict = {"torch_version": torch.__version__, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["device_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["vram_total_gb"] = round(props.total_memory / 1024**3, 2)
        info["capability"] = f"{props.major}.{props.minor}"
        # small matmul benchmark (B=16, M=2048) — smoke only, not a training run
        x = torch.randn(16, 2048, 2048, device="cuda")
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            y = x @ x
        torch.cuda.synchronize()
        info["matmul_5x_2048_s"] = round(time.time() - t0, 3)
        info["checksum"] = float(y.float().mean().item())
    return json.dumps(info)


@app.local_entrypoint()
def main() -> None:
    t0 = time.time()
    result = gpu_smoke.remote()
    wall = round(time.time() - t0, 1)
    print(f"MODAL_SMOKE_RESULT wall_s={wall} result={result}")
    print("MODAL_SMOKE_OK")
    t1 = time.time()
    result2 = src_check.remote()
    print(f"MODAL_SRC_CHECK_RESULT wall_s={round(time.time() - t1, 1)} result={result2}")
    print("MODAL_SRC_CHECK_OK")
