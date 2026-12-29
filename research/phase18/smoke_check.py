"""CPU smoke measurements for issue #11 (no GPU, no Modal run; RULES.md).

Prints real-window (T=14d x 96 chunks, D=128d) forward+backward timings for
6m/25m/100m on this machine and the round-1/2/3 chunk counts from the real
monthly universe. Batch is 1 decision day; N is kept small so the shared
11 GiB machine survives (chunks/step scales ~linearly in N). The Modal GPU
smoke (stage=smoke in modal_k2.py) measures the same numbers on A100 after
the owner approves that run.
"""
from __future__ import annotations

import torch

from trade.signals.k2_100m import build_k2_model, parameter_report
from trade.training.checkpoint import TrainConfig, seed_everything
from trade.training.pretrain import TensorPretrainDataset, count_coin_days, run_smoke


def mk(N: int, rows: int = 8):
    g = torch.Generator().manual_seed(11)
    return TensorPretrainDataset(
        seed=11,
        chunk_x=torch.randn(rows, N, 14, 96, 16, generator=g),
        chunk_obs=torch.ones(rows, N, 14, 96, dtype=torch.bool),
        day_x=torch.randn(rows, N, 128, 12, generator=g),
        day_obs=torch.ones(rows, N, 128, dtype=torch.bool),
        event_x=torch.randn(rows, 128, 8, generator=g),
        event_obs=torch.ones(rows, 128, dtype=torch.bool),
        target=torch.randn(rows, 128, N, 6, 4, generator=g) * 0.01,
        batch_days=1,
    )


def main() -> None:
    torch.set_num_threads(2)
    uni = "data/panel_v3/monthly_universe.parquet"
    import pyarrow.parquet as pq

    ms = pq.read_table(uni, columns=["month_start_ms"]).column(0).to_numpy()
    for label, end_ms in [
        ("round1 <=2021-12-24", 1640332800000),
        ("round2 <=2022-12-24", 1671849600000),
        ("round3 <=2023-12-24", 1703376000000),
    ]:
        print(label, count_coin_days(ms, train_end_ms=end_ms))
    for size, n_coins in [("6m", 8), ("25m", 4), ("100m", 2)]:
        cfg = TrainConfig(size=size, seed=11, max_steps=100)
        seed_everything(11)
        m = build_k2_model(size)
        pv = parameter_report(m)
        rep = run_smoke(m, mk(n_coins), cfg, n_steps=1, warmup_steps=1)
        print(
            f"{size} N={n_coins}: chunks/step={rep.chunks_per_step} "
            f"chunks/h(CPU)={rep.chunks_per_hour:,.0f} s/step={rep.seconds:.1f} "
            f"body={pv['body']:,} loss={rep.first_loss:.3f}"
        )
        del m


if __name__ == "__main__":
    main()
