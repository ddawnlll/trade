"""Phase 14 Looped ~9.4M Transformer multi-horizon pretrain on Modal L40S.

Single-seed entrypoint (call once per seed so results stream seed by seed):
  modal run research/phase14/run_phase14_looped_modal.py --seed 20261221
Pretrain gate (locked): internal-Val Huber < 0.362 (M9/M10 best band) else RL is skipped.
Quality package: EMA(0.999), warmup+cosine LR, grad-clip, loop-drop 0.10, contiguous
day batches (build_day_cross_section_batch), early stopping patience=6, wd=3e-2 (M9 setting).
"""

from __future__ import annotations

import time
from pathlib import Path

import modal

app = modal.App("trade-phase14-looped")
vol = modal.Volume.from_name("trade-phase14", create_if_missing=True)

try:
    _REPO_ROOT = Path(__file__).resolve().parents[2]
except IndexError:  # container re-import
    _REPO_ROOT = Path("/root/repo")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "numpy>=1.26", "pandas>=2.2", "pyarrow>=16.0", "requests>=2.31")
    .add_local_dir(str(_REPO_ROOT / "src"), remote_path="/root/repo/src")
    .add_local_dir(str(_REPO_ROOT / "data" / "unsealed_panel"), remote_path="/root/repo/data/unsealed_panel")
)


def _load_or_build_features() -> dict:
    import sys

    sys.path.insert(0, "/root/repo/src")
    import numpy as np

    cache = Path("/root/vol/features16.npz")
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    from trade.data.panel import load_unsealed_panel
    from trade.signals.house_features import build_house_features_16

    panel = load_unsealed_panel(Path("/root/repo/data/unsealed_panel"))
    house = build_house_features_16(panel, assert_ofi_centered=False)
    out = {
        "x_std": house["x_std_daily"].astype(np.float32),
        "missing": np.sum(~np.isfinite(house["x_raw_daily"]), axis=2).astype(np.int16),
        "day_ts_ms": house["day_ts_ms"].astype(np.int64),
        "day_idxs": house["day_idxs"].astype(np.int64),
        "in_top30_daily": panel.in_top30[house["day_idxs"]],
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    try:
        vol.commit()
    except Exception:
        pass
    return out


@app.function(image=image, gpu="L40S", timeout=3500, volumes={"/root/vol": vol})
def pretrain_seed(seed: int, wd: float = 3e-2) -> str:
    import copy
    import json
    import sys
    from datetime import datetime, timezone

    sys.path.insert(0, "/root/repo/src")
    import numpy as np
    import torch
    import torch.nn as nn

    from trade.data.panel import load_unsealed_panel
    from trade.data.splits import PRETRAIN_LAST_H24_MS
    from trade.device import peak_memory_mb, reset_peak_memory, sync_device
    from trade.signals.cross_asset_mtf import build_day_cross_section_batch, compute_multihorizon_targets_4h
    from trade.signals.house_rl_transformer import LEV_TIERS, encode_lev_cond
    from trade.signals.looped_transformer import (
        LOOPED_LOOP_DROP_P,
        LoopedCrossAssetTradingTransformer,
        count_parameters,
    )

    t_start = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda")
    reset_peak_memory(device)

    panel = load_unsealed_panel(Path("/root/repo/data/unsealed_panel"))
    feats = _load_or_build_features()
    x_std, missing, day_ts, day_idxs = feats["x_std"], feats["missing"], feats["day_ts_ms"], feats["day_idxs"]
    active = feats["in_top30_daily"].astype(bool)
    targets, tmasks = compute_multihorizon_targets_4h(panel, day_idxs, int(PRETRAIN_LAST_H24_MS))

    # aux targets: next-24h realized vol ratio (log) + next-24h funding sum (scaled), clipped
    aux_t = np.full((len(day_idxs), len(panel.symbols), 2), np.nan, dtype=np.float32)
    for di, tbar in enumerate(day_idxs):
        t = int(tbar)
        if t + 24 >= len(panel.ts_ms):
            continue
        seg = panel.r_1h[t + 1: t + 25]
        ok = np.isfinite(panel.sigma_720[t]) & (panel.sigma_720[t] > 0)
        if np.isfinite(seg).sum() >= 20:
            rv = np.nanstd(seg, axis=0) * np.sqrt(8760.0)
            aux_t[di, :, 0] = np.where(ok, np.clip(np.log(np.maximum(rv, 1e-9) / np.maximum(panel.sigma_720[t], 1e-9)), -2, 2), np.nan)
        fseg = panel.funding_per_h[t + 1: t + 25]
        aux_t[di, :, 1] = np.clip(np.nansum(np.where(np.isfinite(fseg), fseg, 0.0), axis=0) * 1e4, -5, 5)

    def _ms(y, m, d, h=0):
        return int(datetime(y, m, d, h, tzinfo=timezone.utc).timestamp() * 1000)

    train_end_ms, val_start_ms = _ms(2022, 4, 30, 23), _ms(2022, 5, 4, 0)
    train_days = np.flatnonzero(day_ts <= train_end_ms)
    val_days = np.flatnonzero(day_ts >= val_start_ms)
    # only pretrain-window days (day_ts <= PRETRAIN_LAST_H24_MS + 24h guard handled by targets)
    train_days = train_days[day_ts[train_days] <= int(PRETRAIN_LAST_H24_MS)]
    val_days = val_days[day_ts[val_days] <= int(PRETRAIN_LAST_H24_MS)]

    def gather(ds):
        xb, mb, idxb = build_day_cross_section_batch(x_std, active, missing, ds, max_slots=30, seq_len=64)
        n_h = targets.shape[2]
        yb = np.zeros((len(ds), 30, n_h), dtype=np.float32)
        ym = np.zeros((len(ds), 30, n_h), dtype=np.float32)
        ab = np.zeros((len(ds), 30, 2), dtype=np.float32)
        am = np.zeros((len(ds), 30, 2), dtype=np.float32)
        for bi, di in enumerate(ds):
            vs = mb[bi]
            if np.any(vs):
                syms = idxb[bi, vs]
                tm = tmasks[di, syms]
                yb[bi, vs] = np.where(tm, targets[di, syms], 0.0)
                ym[bi, vs] = tm.astype(np.float32)
                av = aux_t[di, syms]
                ab[bi, vs] = np.where(np.isfinite(av), av, 0.0)
                am[bi, vs] = np.isfinite(av).astype(np.float32)
        return xb, mb, yb, ym, ab, am

    x_tr, m_tr, y_tr, ym_tr, ab_tr, am_tr = gather(train_days)
    x_va, m_va, y_va, ym_va, ab_va, am_va = gather(val_days)
    print(f"[pretrain seed={seed}] train_days={len(train_days)} val_days={len(val_days)}", flush=True)

    model = LoopedCrossAssetTradingTransformer(head_type="multi_horizon").to(device)
    model.assert_expected_params()
    n_params = count_parameters(model)
    max_epochs, patience, batch_size, lr = 25, 6, 16, 5e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(wd))
    steps_per_epoch = max(1, int(np.ceil(len(train_days) / batch_size)))
    total_steps = max_epochs * steps_per_epoch
    warmup_steps = max(10, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt,
        [torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warmup_steps),
         torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps - warmup_steps), eta_min=lr * 0.05)],
        milestones=[warmup_steps],
    )
    huber = nn.HuberLoss(reduction="none", delta=1.0)
    smooth = nn.SmoothL1Loss(reduction="none")
    shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}
    tier_list = LEV_TIERS

    def lev_batch(bsz: int) -> torch.Tensor:
        rows = []
        for _ in range(bsz):
            t = tier_list[int(rng.integers(0, len(tier_list)))]
            rows.append(encode_lev_cond(t["g_max"], t["sigma_target"], t["net_cap"]))
        return torch.tensor(rows, dtype=torch.float32, device=device)

    def eval_huber(xb_all, mb_all, yb_all, ym_all) -> float:
        model.eval()
        num = den = 0.0
        with torch.no_grad():
            for st in range(0, len(xb_all), 32):
                xb = torch.from_numpy(xb_all[st:st + 32]).to(device)
                mb = torch.from_numpy(mb_all[st:st + 32]).to(device)
                pred, _ = model.forward_mh(xb, mb, torch.tensor([encode_lev_cond(1.0, 0.12, 1.0)] * len(xb), device=device).float(), loop_drop_p=0.0)
                l = huber(pred, torch.from_numpy(yb_all[st:st + 32]).to(device)) * torch.from_numpy(ym_all[st:st + 32]).to(device)
                num += float(l.sum().item()); den += float(ym_all[st:st + 32].sum())
        return num / max(den, 1.0)

    best_val, best_ep, best_state, no_imp = float("inf"), -1, None, 0
    tr_hist: list[float] = []; va_hist: list[float] = []
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(len(train_days))
        ep_loss = 0.0; nb = 0
        for st in range(0, len(train_days), batch_size):
            bi = perm[st:st + batch_size]
            xb = torch.from_numpy(x_tr[bi]).to(device); mb = torch.from_numpy(m_tr[bi]).to(device)
            yb = torch.from_numpy(y_tr[bi]).to(device); ym = torch.from_numpy(ym_tr[bi]).to(device)
            ab = torch.from_numpy(ab_tr[bi]).to(device); am = torch.from_numpy(am_tr[bi]).to(device)
            opt.zero_grad()
            pred, aux = model.forward_mh(xb, mb, lev_batch(len(bi)), loop_drop_p=LOOPED_LOOP_DROP_P)
            loss_mh = (huber(pred, yb) * ym).sum() / torch.clamp(ym.sum(), min=1.0)
            loss_aux = (smooth(aux, ab) * am).sum() / torch.clamp(am.sum(), min=1.0)
            loss = loss_mh + 0.25 * loss_aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            with torch.no_grad():
                msd = model.state_dict()
                for k, v in shadow.items():
                    v.mul_(0.999).add_(msd[k].detach(), alpha=0.001)
            ep_loss += float(loss.item()); nb += 1
        tr_hist.append(ep_loss / max(nb, 1))
        # EMA eval
        backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in shadow}
        model.load_state_dict({**model.state_dict(), **shadow}, strict=False)
        va = eval_huber(x_va, m_va, y_va, ym_va)
        va_hist.append(va)
        if va < best_val - 1e-5:
            best_val, best_ep, no_imp = va, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            no_imp += 1
        model.load_state_dict({**model.state_dict(), **backup}, strict=False)
        print(f"[seed={seed}] ep={ep} train={tr_hist[-1]:.4f} valEMA={va:.4f} best={best_val:.4f}@{best_ep}", flush=True)
        if no_imp >= patience:
            break
    sync_device(device)
    ckpt = Path(f"/root/vol/looped_pretrain_seed{seed}.pt")
    torch.save({"state_dict": best_state, "seed": seed, "best_val": best_val, "best_epoch": best_ep}, ckpt)
    vol.commit()
    info = {
        "seed": int(seed), "wd": float(wd), "n_params": n_params, "best_epoch": int(best_ep), "epochs_ran": len(tr_hist),
        "best_val_huber": float(best_val), "gate_pass_lt_0.362": bool(best_val < 0.362),
        "train_loss_history": [float(x) for x in tr_hist], "val_huber_history": [float(x) for x in va_hist],
        "peak_vram_mb": round(float(peak_memory_mb(device)), 1), "elapsed_s": round(time.time() - t_start, 1),
        "checkpoint": str(ckpt),
    }
    print("PRETRAIN_SEED_DONE " + json.dumps(info), flush=True)
    return json.dumps(info)


@app.function(image=image, gpu="L40S", timeout=3500, volumes={"/root/vol": vol})
def sft_seed(seed: int) -> str:
    import copy
    import json
    import sys
    from datetime import datetime, timezone

    sys.path.insert(0, "/root/repo/src")
    import numpy as np
    import torch

    from trade.data.panel import load_unsealed_panel
    from trade.data.splits import PRETRAIN_LAST_H24_MS
    from trade.device import peak_memory_mb, reset_peak_memory, sync_device
    from trade.signals.cross_asset_mtf import build_day_cross_section_batch
    from trade.signals.factors import build_daily_features_12
    from trade.signals.looped_transformer import (
        LoopedCrossAssetTradingTransformer,
        count_parameters,
        encode_lev_cond,
    )
    from trade.signals.meta_linear import DAILY_VOL_TARGET_1X, compute_daily_labels_and_costs, volnorm_llog_loss

    t_start = time.time()
    torch.manual_seed(seed)
    device = torch.device("cuda")
    reset_peak_memory(device)
    panel = load_unsealed_panel(Path("/root/repo/data/unsealed_panel"))
    feats = _load_or_build_features()
    x_std, missing, day_ts, day_idxs = feats["x_std"], feats["missing"], feats["day_ts_ms"], feats["day_idxs"]
    active = feats["in_top30_daily"].astype(bool)
    # E6 anchor daily signal (core feature 0), aligned to house day rows by ts
    d12 = build_daily_features_12(panel, assert_ofi_centered=False)
    ts_to_row12 = {int(ts): i for i, ts in enumerate(d12["day_ts_ms"])}
    base_daily = np.full((len(day_ts), len(panel.symbols)), np.nan, dtype=np.float64)
    for di, ts in enumerate(day_ts):
        r = ts_to_row12.get(int(ts))
        if r is not None:
            base_daily[di] = d12["x_core_daily"][r, :, 0]
    labels = compute_daily_labels_and_costs(panel, day_idxs)
    sigma_daily = panel.sigma_ann[day_idxs]

    def _ms(y, m, d, h=0):
        return int(datetime(y, m, d, h, tzinfo=timezone.utc).timestamp() * 1000)

    train_end_ms, val_start_ms = _ms(2022, 4, 30, 23), _ms(2022, 5, 4, 0)
    train_days = np.flatnonzero((day_ts <= train_end_ms) & (day_ts <= int(PRETRAIN_LAST_H24_MS)))
    val_days = np.flatnonzero((day_ts >= val_start_ms) & (day_ts <= int(PRETRAIN_LAST_H24_MS)))

    mh = LoopedCrossAssetTradingTransformer(head_type="multi_horizon")
    ckpt = torch.load(f"/root/vol/looped_pretrain_seed{seed}.pt", map_location="cpu", weights_only=True)
    mh.load_state_dict(ckpt["state_dict"])
    model = LoopedCrossAssetTradingTransformer(head_type="rl_actor_critic")
    model.load_backbone_from(mh)
    model.init_zero_rl_heads()
    model.assert_expected_params()
    n_params = count_parameters(model)
    model = model.to(device)
    lev1x = torch.tensor([encode_lev_cond(1.0, 0.12, 1.0)], dtype=torch.float32, device=device)

    def chunk_tensors(ds) -> dict:
        xb, mb, idxb = build_day_cross_section_batch(x_std, active, missing, ds, max_slots=30, seq_len=64)
        T = len(ds)
        sb = np.zeros((T, 30), dtype=np.float32); sa = np.ones((T, 30), dtype=np.float32)
        r24 = np.zeros((T, 30), dtype=np.float32); f24 = np.zeros((T, 30), dtype=np.float32)
        c1w = np.full((T, 30), 0.00125, dtype=np.float32); vm = np.zeros((T, 30), dtype=bool)
        for bi, di in enumerate(ds):
            vs = mb[bi]
            if not np.any(vs):
                continue
            syms = idxb[bi, vs]
            sb_s = base_daily[di, syms]; sa_s = sigma_daily[di, syms]
            r_s = labels["ret_24h"][di, syms]; f_s = labels["fund_24h"][di, syms]; c_s = labels["cost_1w"][di, syms]
            ok = np.isfinite(sb_s) & np.isfinite(sa_s) & (sa_s > 0) & np.isfinite(r_s) & np.isfinite(f_s)
            sb[bi, vs] = np.where(ok, sb_s, 0.0); sa[bi, vs] = np.where(ok, sa_s, 1.0)
            r24[bi, vs] = np.where(ok, r_s, 0.0); f24[bi, vs] = np.where(ok, f_s, 0.0)
            c1w[bi, vs] = np.where(np.isfinite(c_s), c_s, 0.00125); vm[bi, vs] = ok
        return {"x": torch.from_numpy(xb), "m": torch.from_numpy(mb), "sb": torch.from_numpy(sb),
                "sa": torch.from_numpy(sa), "r24": torch.from_numpy(r24), "f24": torch.from_numpy(f24),
                "c1w": torch.from_numpy(c1w), "vm": torch.from_numpy(vm)}

    def chunk_loss(ct: dict, *, training: bool) -> torch.Tensor:
        xb = ct["x"].to(device); mb = ct["m"].to(device)
        B = xb.size(0)
        lev = lev1x.expand(B, 3).contiguous()
        state = torch.zeros(B, xb.size(1), 4, device=device)
        out = model.forward_rl(xb, mb, lev, state, ct["sb"].to(device))
        sig = out["mu"]; res = out["res_mu"]
        vm = ct["vm"].to(device)
        obj, _ = volnorm_llog_loss(sig, ct["sa"].to(device), ct["r24"].to(device), ct["f24"].to(device),
                                   ct["c1w"].to(device), vm, daily_sigma_target=DAILY_VOL_TARGET_1X,
                                   g_max=1.0, m_cost=2.0, eps_c=1e-4, lambda_var=0.5)
        pen = 0.05 * (torch.sum((res * vm.to(res.dtype))**2) / torch.clamp(vm.to(res.dtype).sum(), min=1.0))
        _ = training
        return obj + pen

    train_chunks = [chunk_tensors(train_days[i:i+32]) for i in range(0, len(train_days), 32) if len(train_days[i:i+32]) >= 2]
    val_chunk = chunk_tensors(val_days)
    # step-0 parity vs E6 anchor on val chunk
    model.eval()
    with torch.no_grad():
        xb = val_chunk["x"].to(device); mb = val_chunk["m"].to(device)
        lev = lev1x.expand(xb.size(0), 3).contiguous()
        out0 = model.forward_rl(xb, mb, lev, torch.zeros(xb.size(0), xb.size(1), 4, device=device), val_chunk["sb"].to(device))
        vm0 = val_chunk["vm"].to(device)
        step0_err = float((out0["mu"] - val_chunk["sb"].to(device)).abs()[vm0].max().item()) if vm0.any() else 0.0
        val0 = float(chunk_loss(val_chunk, training=False).item())
    assert step0_err == 0.0, f"SFT step0 parity violated: {step0_err}"
    print(f"[sft seed={seed}] step0_err={step0_err} val0={val0:.6f} train_chunks={len(train_chunks)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=3e-2)
    max_epochs, patience = 20, 5
    best_val, best_ep, best_state, no_imp = val0, 0, copy.deepcopy(model.state_dict()), 0
    tr_hist: list[float] = []; va_hist: list[float] = [val0]
    for ep in range(1, max_epochs + 1):
        model.train()
        ep_loss = 0.0
        for ct in train_chunks:
            opt.zero_grad()
            loss = chunk_loss(ct, training=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
        tr_hist.append(ep_loss / max(len(train_chunks), 1))
        model.eval()
        with torch.no_grad():
            va = float(chunk_loss(val_chunk, training=False).item())
        va_hist.append(va)
        if va < best_val - 1e-7:
            best_val, best_ep, no_imp = va, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            no_imp += 1
        print(f"[sft seed={seed}] ep={ep} train={tr_hist[-1]:.6f} val={va:.6f} best={best_val:.6f}@{best_ep}", flush=True)
        if no_imp >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    ckpt_out = Path(f"/root/vol/looped_sft_seed{seed}.pt")
    torch.save({"state_dict": best_state, "seed": seed, "best_val": best_val, "best_epoch": best_ep, "step0_err": step0_err}, ckpt_out)
    # deterministic daily signals (all days, lev1x) for bagging stage
    sig_daily = np.full((len(day_ts), len(panel.symbols)), np.nan, dtype=np.float64)
    all_days = np.arange(len(day_ts))
    with torch.no_grad():
        for st in range(0, len(all_days), 32):
            ds = all_days[st:st+32]
            xb, mb, idxb = build_day_cross_section_batch(x_std, active, missing, ds, max_slots=30, seq_len=64)
            xb_t = torch.from_numpy(xb).to(device); mb_t = torch.from_numpy(mb).to(device)
            lev = lev1x.expand(len(ds), 3).contiguous()
            sb = np.zeros((len(ds), 30), dtype=np.float32)
            for bi, di in enumerate(ds):
                vs = mb[bi]
                if np.any(vs):
                    sb[bi, vs] = np.where(np.isfinite(base_daily[di, idxb[bi, vs]]), base_daily[di, idxb[bi, vs]], 0.0)
            out = model.forward_rl(xb_t, mb_t, lev, torch.zeros(len(ds), 30, 4, device=device), torch.from_numpy(sb).to(device))
            mu = out["mu"].cpu().numpy()
            for bi, di in enumerate(ds):
                vs = mb[bi]
                if np.any(vs):
                    syms = idxb[bi, vs]
                    ok = np.isfinite(base_daily[di, syms])
                    sig_daily[di, syms[ok]] = mu[bi, np.flatnonzero(vs)[ok]]
    np.savez_compressed(f"/root/vol/sft_sig_seed{seed}.npz", sig=sig_daily, day_ts_ms=day_ts.astype(np.int64),
                        symbols=np.asarray(panel.symbols))
    vol.commit()
    sync_device(device)
    info = {"seed": int(seed), "n_params": n_params, "step0_err": step0_err, "val0_llog": float(val0),
            "best_val_llog": float(best_val), "best_epoch": int(best_ep), "epochs_ran": len(tr_hist),
            "gate_pass_le_-0.00080": bool(best_val <= -0.00080), "train_loss_history": [float(x) for x in tr_hist],
            "val_loss_history": [float(x) for x in va_hist], "peak_vram_mb": round(float(peak_memory_mb(device)), 1),
            "elapsed_s": round(time.time() - t_start, 1), "checkpoint": str(ckpt_out)}
    print("SFT_SEED_DONE " + json.dumps(info), flush=True)
    return json.dumps(info)


@app.function(image=image, gpu="L40S", timeout=3500, volumes={"/root/vol": vol})
def rl_seed(seed: int) -> str:
    """PPO post-training of the SFT looped model (M10b pattern): Gaussian residual + risk_mult
    actions, KL-to-frozen-SFT-ref penalty, best-iter selection by internal-Val VolNorm L_log."""
    import copy
    import json
    import math
    import sys
    from datetime import datetime, timezone

    sys.path.insert(0, "/root/repo/src")
    import numpy as np
    import torch

    from trade.data.panel import load_unsealed_panel
    from trade.data.splits import PRETRAIN_LAST_H24_MS
    from trade.device import peak_memory_mb, reset_peak_memory, sync_device
    from trade.engine.rl_env import CryptoPerpTradingEnv
    from trade.signals.cross_asset_mtf import build_day_cross_section_batch
    from trade.signals.factors import build_daily_features_12
    from trade.signals.large_rl_transformer import _build_env_tensors
    from trade.signals.looped_transformer import LoopedCrossAssetTradingTransformer, encode_lev_cond
    from trade.signals.meta_linear import DAILY_VOL_TARGET_1X, compute_daily_labels_and_costs, volnorm_llog_loss

    t_start = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 777)
    device = torch.device("cuda")
    reset_peak_memory(device)
    panel = load_unsealed_panel(Path("/root/repo/data/unsealed_panel"))
    feats = _load_or_build_features()
    x_std, missing, day_ts, day_idxs = feats["x_std"], feats["missing"], feats["day_ts_ms"], feats["day_idxs"]
    active = feats["in_top30_daily"].astype(bool)
    d12 = build_daily_features_12(panel, assert_ofi_centered=False)
    ts_to_row12 = {int(ts): i for i, ts in enumerate(d12["day_ts_ms"])}
    base_daily = np.full((len(day_ts), len(panel.symbols)), np.nan, dtype=np.float64)
    for di, ts in enumerate(day_ts):
        r = ts_to_row12.get(int(ts))
        if r is not None:
            base_daily[di] = d12["x_core_daily"][r, :, 0]
    labels = compute_daily_labels_and_costs(panel, day_idxs)
    sigma_daily = panel.sigma_ann[day_idxs]

    def _ms(y, m, d, h=0):
        return int(datetime(y, m, d, h, tzinfo=timezone.utc).timestamp() * 1000)

    train_end_ms, val_start_ms = _ms(2022, 4, 30, 23), _ms(2022, 5, 4, 0)
    train_days = np.flatnonzero((day_ts <= train_end_ms) & (day_ts <= int(PRETRAIN_LAST_H24_MS)))
    val_days = np.flatnonzero((day_ts >= val_start_ms) & (day_ts <= int(PRETRAIN_LAST_H24_MS)))

    model = LoopedCrossAssetTradingTransformer(head_type="rl_actor_critic")
    ck = torch.load(f"/root/vol/looped_sft_seed{seed}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ck["state_dict"])
    model = model.to(device)
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    lev1x = torch.tensor([encode_lev_cond(1.0, 0.12, 1.0)], dtype=torch.float32, device=device)
    tr_ct = _build_env_tensors(x_std, base_daily, sigma_daily, active, missing, labels, train_days, device, max_slots=30)

    def heads_from_h(mdl, hb, mb, state3):
        state4 = torch.cat([state3.to(hb.dtype), torch.zeros(state3.shape[0], state3.shape[1], 1, device=hb.device, dtype=hb.dtype)], dim=-1)
        am_f = mb.to(hb.dtype).unsqueeze(-1)
        hs = (hb + mdl.state_proj(state4)) * am_f
        mu_raw = mdl.actor_head(hs).squeeze(-1) * mb.to(hb.dtype)
        denom = torch.clamp(am_f.sum(dim=1), min=1.0)
        h_pool = (hs * am_f).sum(dim=1) / denom
        rm_raw = mdl.risk_mult_head(h_pool).squeeze(-1)
        val = mdl.critic_head(h_pool).squeeze(-1)
        return mu_raw, rm_raw, val

    def encode_all(mdl, ct_x, ct_m, days_idx):
        mdl.eval()
        outs = []
        with torch.no_grad():
            for st in range(0, len(days_idx), 32):
                xb = ct_x[st:st+32]; mb = ct_m[st:st+32]
                lev = lev1x.expand(len(xb), 3).contiguous()
                outs.append(mdl.encode_backbone(xb, mb, lev, loop_drop_p=0.0))
        return torch.cat(outs, dim=0)

    ref_h_all = encode_all(ref, tr_ct["x"], tr_ct["m"], train_days)
    # val chunk (SFT-style) for best-iter selection
    def chunk_tensors(ds) -> dict:
        xb, mb, idxb = build_day_cross_section_batch(x_std, active, missing, ds, max_slots=30, seq_len=64)
        T = len(ds)
        sb = np.zeros((T, 30), dtype=np.float32); sa = np.ones((T, 30), dtype=np.float32)
        r24 = np.zeros((T, 30), dtype=np.float32); f24 = np.zeros((T, 30), dtype=np.float32)
        c1w = np.full((T, 30), 0.00125, dtype=np.float32); vm = np.zeros((T, 30), dtype=bool)
        for bi, di in enumerate(ds):
            vs = mb[bi]
            if not np.any(vs):
                continue
            syms = idxb[bi, vs]
            sb_s = base_daily[di, syms]; sa_s = sigma_daily[di, syms]
            r_s = labels["ret_24h"][di, syms]; f_s = labels["fund_24h"][di, syms]; c_s = labels["cost_1w"][di, syms]
            ok = np.isfinite(sb_s) & np.isfinite(sa_s) & (sa_s > 0) & np.isfinite(r_s) & np.isfinite(f_s)
            sb[bi, vs] = np.where(ok, sb_s, 0.0); sa[bi, vs] = np.where(ok, sa_s, 1.0)
            r24[bi, vs] = np.where(ok, r_s, 0.0); f24[bi, vs] = np.where(ok, f_s, 0.0)
            c1w[bi, vs] = np.where(np.isfinite(c_s), c_s, 0.00125); vm[bi, vs] = ok
        return {"x": torch.from_numpy(xb), "m": torch.from_numpy(mb), "sb": torch.from_numpy(sb),
                "sa": torch.from_numpy(sa), "r24": torch.from_numpy(r24), "f24": torch.from_numpy(f24),
                "c1w": torch.from_numpy(c1w), "vm": torch.from_numpy(vm)}

    val_chunk = chunk_tensors(val_days)

    def val_loss_det() -> float:
        model.eval()
        with torch.no_grad():
            xb = val_chunk["x"].to(device); mb = val_chunk["m"].to(device)
            lev = lev1x.expand(xb.size(0), 3).contiguous()
            out = model.forward_rl(xb, mb, lev, torch.zeros(xb.size(0), xb.size(1), 4, device=device), val_chunk["sb"].to(device))
            vm = val_chunk["vm"].to(device)
            obj, _ = volnorm_llog_loss(out["mu"], val_chunk["sa"].to(device), val_chunk["r24"].to(device),
                                       val_chunk["f24"].to(device), val_chunk["c1w"].to(device), vm,
                                       daily_sigma_target=DAILY_VOL_TARGET_1X, g_max=1.0, m_cost=2.0, eps_c=1e-4, lambda_var=0.5)
            pen = 0.05 * (torch.sum((out["res_mu"] * vm.to(out["res_mu"].dtype))**2) / torch.clamp(vm.to(out["res_mu"].dtype).sum(), min=1.0))
            return float((obj + pen).item())

    def gauss_lp(a, mu, std, mask_f):
        lp = -0.5 * (((a - mu) / std) ** 2 + 2.0 * torch.log(std) + math.log(2.0 * math.pi))
        return (lp * mask_f).sum(dim=-1) / torch.clamp(mask_f.sum(dim=-1), min=1.0)

    def gauss_kl(mu_p, std_p, mu_r, std_r, mask_f):
        kl = torch.log(std_r / std_p) + (std_p**2 + (mu_p - mu_r) ** 2) / (2.0 * std_r**2) - 0.5
        return (kl * mask_f).sum(dim=-1) / torch.clamp(mask_f.sum(dim=-1), min=1.0)

    n_iters, ep_len, ppo_epochs = 12, 64, 2
    gamma, gae_lam, clip_eps, beta_kl = 0.99, 0.95, 0.20, 0.05
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-2)
    rm_std = torch.tensor(0.20, device=device)
    best_val = val_loss_det()
    val0 = best_val
    best_iter, best_state = 0, copy.deepcopy(model.state_dict())
    history = [{"iter": 0, "val_llog": float(val0)}]
    print(f"[rl seed={seed}] iter0 val_llog={val0:.6f}", flush=True)
    max_start = max(0, len(train_days) - ep_len)
    for it in range(1, n_iters + 1):
        s0 = int(rng.integers(0, max_start + 1))
        sl = slice(s0, min(s0 + ep_len, len(train_days)))
        t_ep = sl.stop - sl.start
        env = CryptoPerpTradingEnv(tr_ct["sa"][sl], tr_ct["r24"][sl], tr_ct["f24"][sl], tr_ct["c1w"][sl],
                                   tr_ct["obs_m"][sl], label_mask=tr_ct["vm"][sl], sym_ids=tr_ct["sym_ids"][sl],
                                   n_global_syms=tr_ct["n_global"])
        state = env.reset(batch_size=1)
        states_buf = torch.empty((t_ep, 30, 3), device=device)
        acts_buf = torch.empty((t_ep, 30), device=device); rm_acts_buf = torch.empty(t_ep, device=device)
        old_lp = torch.empty(t_ep, device=device); old_val = torch.empty(t_ep, device=device)
        rew_buf = torch.empty(t_ep, device=device); done_buf = torch.empty(t_ep, device=device)
        ref_mu_buf = torch.empty((t_ep, 30), device=device); ref_rm_buf = torch.empty(t_ep, device=device)
        ref_std = torch.exp(torch.clamp(ref.actor_log_std, -3.0, -0.5)).detach()
        model.eval()
        with torch.no_grad():
            lev_slice = lev1x.expand(t_ep, 3).contiguous()
            h_roll = model.encode_backbone(tr_ct["x"][sl], tr_ct["m"][sl], lev_slice, loop_drop_p=0.0)
            cur_std = torch.exp(torch.clamp(model.actor_log_std, -3.0, -0.5))
            for ti in range(t_ep):
                states_buf[ti] = state[0]
                mb = tr_ct["m"][sl][ti:ti+1]
                mu_r, rm_mu, val = heads_from_h(model, h_roll[ti:ti+1], mb, state)
                mu_ref, rm_ref, _ = heads_from_h(ref, ref_h_all[sl][ti:ti+1], mb, state)
                act = mu_r + torch.randn_like(mu_r) * cur_std
                rm_act = rm_mu + torch.randn_like(rm_mu) * rm_std
                rm_exec = 1.0 + 0.50 * torch.tanh(rm_act)
                sig = torch.clamp(tr_ct["sb"][sl][ti:ti+1] + 0.50 * torch.tanh(act), -1.0, 1.0)
                st_out = env.step(ti, sig, rm_exec)
                acts_buf[ti] = act[0]; rm_acts_buf[ti] = rm_act[0]
                lp_sig = gauss_lp(act, mu_r, cur_std, mb.float())[0]
                lp_rm = (-0.5 * (((rm_act - rm_mu) / rm_std) ** 2 + 2.0 * torch.log(rm_std) + math.log(2.0 * math.pi)))[0]
                old_lp[ti] = lp_sig + 0.25 * lp_rm
                old_val[ti] = val[0]; rew_buf[ti] = st_out["reward"][0]
                done_buf[ti] = st_out["newly_ruined"][0].float()
                ref_mu_buf[ti] = mu_ref[0]; ref_rm_buf[ti] = rm_ref[0]
                state = st_out["next_state"]
        adv = torch.zeros(t_ep, device=device); last_gae = 0.0
        for ti in reversed(range(t_ep)):
            nxt = 0.0 if ti == t_ep - 1 else float(old_val[ti+1].item())
            non_term = 1.0 - float(done_buf[ti].item())
            delta = float(rew_buf[ti].item()) + gamma * nxt * non_term - float(old_val[ti].item())
            last_gae = delta + gamma * gae_lam * non_term * last_gae
            adv[ti] = last_gae
        ret = adv + old_val
        adv_norm = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
        model.eval()
        last_loss, last_kl = 0.0, 0.0
        mb_f = tr_ct["m"][sl].float()
        for _ in range(ppo_epochs):
            opt.zero_grad()
            lev_slice = lev1x.expand(t_ep, 3).contiguous()
            hb = model.encode_backbone(tr_ct["x"][sl], tr_ct["m"][sl], lev_slice, loop_drop_p=0.0)
            mu_n, rm_n, val_n = heads_from_h(model, hb, tr_ct["m"][sl], states_buf)
            std_n = torch.exp(torch.clamp(model.actor_log_std, -3.0, -0.5))
            lp_sig = gauss_lp(acts_buf, mu_n, std_n, mb_f)
            lp_rm = -0.5 * (((rm_acts_buf - rm_n) / rm_std) ** 2 + 2.0 * torch.log(rm_std) + math.log(2.0 * math.pi))
            new_lp = lp_sig + 0.25 * lp_rm
            ratio = torch.exp(torch.clamp(new_lp - old_lp, -10.0, 10.0))
            surr = -torch.mean(torch.minimum(ratio * adv_norm, torch.clamp(ratio, 1-clip_eps, 1+clip_eps) * adv_norm))
            vloss = torch.mean((val_n - ret) ** 2)
            kl = torch.mean(gauss_kl(mu_n, std_n, ref_mu_buf, ref_std, mb_f)) + 0.25 * torch.mean(((rm_n - ref_rm_buf) ** 2) / (2 * rm_std**2))
            ent = 0.5 * (1.0 + math.log(2.0 * math.pi) + 2.0 * torch.log(std_n))
            loss = surr + 0.5 * vloss + beta_kl * kl - 0.005 * ent
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss, last_kl = float(loss.item()), float(kl.item())
        va = val_loss_det()
        history.append({"iter": it, "loss": float(last_loss), "kl": float(last_kl), "val_llog": float(va)})
        if va < best_val - 1e-7:
            best_val, best_iter, best_state = va, it, copy.deepcopy(model.state_dict())
        print(f"[rl seed={seed}] iter={it} loss={last_loss:.5f} kl={last_kl:.5f} val={va:.6f} best={best_val:.6f}@{best_iter}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    ckpt_out = Path(f"/root/vol/looped_rl_seed{seed}.pt")
    torch.save({"state_dict": best_state, "seed": seed, "best_iter": best_iter, "best_val": best_val, "val0": val0}, ckpt_out)
    sig_daily = np.full((len(day_ts), len(panel.symbols)), np.nan)
    rm_daily = np.ones(len(day_ts))
    all_days = np.arange(len(day_ts))
    with torch.no_grad():
        for st in range(0, len(all_days), 32):
            ds = all_days[st:st+32]
            xb, mb, idxb = build_day_cross_section_batch(x_std, active, missing, ds, max_slots=30, seq_len=64)
            sb = np.zeros((len(ds), 30), dtype=np.float32)
            for bi, di in enumerate(ds):
                vs = mb[bi]
                if np.any(vs):
                    sb[bi, vs] = np.where(np.isfinite(base_daily[di, idxb[bi, vs]]), base_daily[di, idxb[bi, vs]], 0.0)
            out = model.forward_rl(torch.from_numpy(xb).to(device), torch.from_numpy(mb).to(device),
                                   lev1x.expand(len(ds), 3).contiguous(), torch.zeros(len(ds), 30, 4, device=device),
                                   torch.from_numpy(sb).to(device))
            mu = out["mu"].cpu().numpy(); rm_daily[ds] = out["risk_mult"].cpu().numpy()
            for bi, di in enumerate(ds):
                vs = mb[bi]
                if np.any(vs):
                    syms = idxb[bi, vs]; ok = np.isfinite(base_daily[di, syms])
                    sig_daily[di, syms[ok]] = mu[bi, np.flatnonzero(vs)[ok]]
    np.savez_compressed(f"/root/vol/rl_sig_seed{seed}.npz", sig=sig_daily, rm=rm_daily,
                        day_ts_ms=day_ts.astype(np.int64), symbols=np.asarray(panel.symbols))
    vol.commit()
    sync_device(device)
    info = {"seed": int(seed), "val0_llog": float(val0), "best_val_llog": float(best_val), "best_iter": int(best_iter),
            "n_iters": int(n_iters), "history": history, "peak_vram_mb": round(float(peak_memory_mb(device)), 1),
            "elapsed_s": round(time.time() - t_start, 1), "checkpoint": str(ckpt_out)}
    print("RL_SEED_DONE " + json.dumps(info), flush=True)
    return json.dumps(info)


@app.function(image=image, gpu="L40S", timeout=1200, volumes={"/root/vol": vol})
def assemble_signals() -> str:
    import json
    import sys

    sys.path.insert(0, "/root/repo/src")
    import numpy as np

    def _avg(paths):
        acc = None; day_ts = None; symbols = None
        for p in paths:
            z = np.load(p)
            day_ts = z["day_ts_ms"]; symbols = z["symbols"]
            s = z["sig"].astype(np.float64)
            acc = s.copy() if acc is None else acc + np.where(np.isfinite(s), s, 0.0)
            if acc is not None and p != paths[0]:
                pass
        # mean over finite contributions per-seed (seeds share the same valid mask by construction)
        return acc / len(paths), day_ts, symbols

    seeds = [20261221, 20261222, 20261223]
    sft_sig, day_ts, symbols = _avg([f"/root/vol/sft_sig_seed{s}.npz" for s in seeds])
    rl_sig, _, _ = _avg([f"/root/vol/rl_sig_seed{s}.npz" for s in seeds])
    rm_acc = None
    for s in seeds:
        r = np.load(f"/root/vol/rl_sig_seed{s}.npz")["rm"].astype(np.float64)
        rm_acc = r.copy() if rm_acc is None else rm_acc + r
    rm_mean = rm_acc / len(seeds)
    out = Path("/root/vol/signals_phase14.npz")
    np.savez_compressed(out, sig_L10a_sft=np.clip(sft_sig, -1, 1), sig_L10b_rl=np.clip(rl_sig, -1, 1),
                        rm_L10b_rl=rm_mean, day_ts_ms=np.asarray(day_ts, dtype=np.int64), symbols=np.asarray(symbols))
    vol.commit()
    info = {"sft_finite_frac": float(np.isfinite(sft_sig).mean()), "rl_finite_frac": float(np.isfinite(rl_sig).mean()),
            "rm_mean": float(np.nanmean(rm_mean)), "rm_min": float(np.nanmin(rm_mean)), "rm_max": float(np.nanmax(rm_mean)),
            "shape": list(sft_sig.shape), "checkpoint": str(out)}
    print("ASSEMBLE_DONE " + json.dumps(info), flush=True)
    return json.dumps(info)


@app.local_entrypoint()
def main(seed: int = 20261221, stage: str = "pretrain", wd: float = 3e-2) -> None:
    if stage == "sft":
        result = sft_seed.remote(int(seed))
        print(f"LOOPED_SFT_RESULT seed={seed} {result}")
    elif stage == "rl":
        result = rl_seed.remote(int(seed))
        print(f"LOOPED_RL_RESULT seed={seed} {result}")
    elif stage == "assemble":
        result = assemble_signals.remote()
        print(f"LOOPED_ASSEMBLE_RESULT {result}")
    else:
        result = pretrain_seed.remote(int(seed), float(wd))
        print(f"LOOPED_PRETRAIN_RESULT seed={seed} {result}")
