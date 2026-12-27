"""Auditor-fix supplement: merge Modal-log RL histories + pretrain gap ratios into training results."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
logs = json.loads((ROOT / "research/phase14/modal_run_logs.json").read_text())
train = json.loads((ROOT / "research/phase14/looped_training_results.json").read_text())

by_marker: dict[str, dict[int, dict]] = {}
for r in logs:
    res = r["result"]
    if isinstance(res, dict) and "seed" in res:
        by_marker.setdefault(r["marker"], {})[int(res["seed"])] = res

# RL histories (iter, loss, kl, val_llog) verbatim from Modal logs
rl_hist = {}
for seed, res in sorted(by_marker.get("RL_SEED_DONE", {}).items()):
    rl_hist[str(seed)] = res["history"]
train["rl_histories_from_modal_logs"] = rl_hist

# Pretrain gap ratios: train loss in logs is combined (MH Huber + 0.25*aux SmoothL1);
# val is MH Huber only (EMA eval). Ratio reported both at best epoch and final epoch, with caveat.
gaps = {}
for seed, res in sorted(by_marker.get("PRETRAIN_SEED_DONE", {}).items()):
    th, vh = res["train_loss_history"], res["val_huber_history"]
    be = int(res["best_epoch"])
    gaps[str(seed)] = {
        "best_epoch": be,
        "train_loss_at_best_epoch_combined": th[be - 1],
        "val_huber_at_best_epoch": vh[be - 1],
        "val_over_train_at_best": vh[be - 1] / th[be - 1],
        "train_loss_final_combined": th[-1],
        "val_huber_final": vh[-1],
        "val_over_train_final": vh[-1] / th[-1],
        "note": "train loss includes +0.25*aux SmoothL1 term; val is MH Huber only. M9 reference gap ~2.7x was train-MH vs val-MH at early epochs.",
    }
train["pretrain_gap_ratios"] = gaps

# Modal cost accounting placeholder filled by report script (billing CLI totals recorded manually)
out = ROOT / "research/phase14/looped_training_results.json"
out.write_text(json.dumps(train, indent=1, default=str), encoding="utf-8")
print("gaps:", json.dumps(gaps, indent=1))
for seed, hist in rl_hist.items():
    print(f"RL seed={seed} iters={len(hist)} best_iter={max(hist, key=lambda h: -h.get('val_llog', 0)) if False else ''} hist0={hist[0]} hist_last={hist[-1]}")
print(f"wrote {out}")
