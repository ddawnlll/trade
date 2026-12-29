# Modal training pipeline (issue #11) — measured numbers and owner gate

Code: `src/trade/training/` (`checkpoint.py`, `cost.py`, `pretrain.py`) ·
Modal app: `research/phase18/modal_k2.py` · Tests: `tests/test_phase18_k2_training.py` ·
Check script: `research/phase18/smoke_check.py` (CPU) and `modal run research/phase18/modal_k2.py --stage smoke` (GPU)

## What the pipeline guarantees

| Requirement (issue #11) | Where it is coded | How it is proven here |
|---|---|---|
| Resume from where it stopped, fixed seed, never redo finished steps | `save_checkpoint`/`load_checkpoint` store model + AdamW + scheduler + RNG (python/numpy/torch CPU+CUDA) + config + step; batches are a pure function of (seed, step) | `test_interrupted_training_resumes_to_the_same_result`: 2 steps → checkpoint → fresh model/optimizer → 2 more steps == 4 straight steps, **max weight diff 0.0**, loss tail identical |
| Resume never silently continues on wrong run/data | Config/seed/step must match or `ResumeMismatchError`; payload SHA-256 inside the file; truncated file → `CheckpointError` | `test_resume_refuses_wrong_seed_and_wrong_step`, `test_corrupt_checkpoint_fails_closed` |
| Sealed data never enters training | `TrainConfig.train_end_ms` wall at 2025-01-01; dataset refuses decision days ≥ seal | `test_sealed_data_is_refused` |
| Stop itself near the spend ceiling | Mandatory `--max-spend-usd` (`require_spend_ceiling` fails closed without one); measured GPU-seconds per 10 steps go to a Volume ledger; loop stops (`stop_reason="spend_ceiling"`) at ≥90% of cap, warns at ≥75% | `test_spend_ceiling_is_mandatory_and_stops_training` + real A100 smoke run billed `$0.0105` (`0.021%` of `$50` cap) to the Volume ledger |
| No Modal app left open | Ephemeral `modal run` per stage, timeout on every function (smoke 1800 s, train 24 h / 86400 s Modal max, cleanup 300 s), `cleanup_check` stage lists apps | `test_no_open_app_policy_is_declared`, `test_modal_app_file_declares_owner_gate_and_timeouts`; verified after real GPU smoke (`cleanup_check` returned `count: 0`, `modal app list` shows all `trade-phase18-k2` apps `stopped`, 0 tasks) |

## Measured throughput (GPU on Modal A100-80GB + CPU baseline)

Full windows: `T=14 days × 96 chunks`, `D=128 days`.

### GPU smoke (Modal `NVIDIA A100-SXM4-80GB`, real window shapes, fp32)

Run: `modal run research/phase18/modal_k2.py --stage smoke --size 100m --max-spend-usd 50`
(Modal app `ap-RuL570INwLzNKZ5f1AoRVq`, 1 warmup + 3 timed steps, `batch_days=4`, `N=32` coins):

| Metric | Measured value |
|---|---:|
| GPU | `NVIDIA A100-SXM4-80GB` ($2.69/h) |
| Model params (body / total) | 99,230,208 / 99,383,411 |
| Batch shape | `batch_days=4`, `N=32`, `14d × 96` |
| Window chunks / step (`B×N×14×96`) | 172,032 |
| Timed seconds (3 steps) | 14.08 s (4.69 s/step) |
| **Window chunks / hour (A100-80GB)** | **131,948,174** (36,652 chunks/s) |
| **Unique decision-day chunks / hour** (`÷ 14` overlap) | **9,424,870** (2,618 chunks/s) |
| Peak VRAM allocated (fp32) | 74,795 MiB (73.04 GiB / 80 GiB) |
| Loss (step 1 → step 3, synthetic) | 2.9666 → 0.8484 (finite) |
| Smoke wall time / billed spend | 22.34 s / **$0.0105** (0.021% of $50 cap) |

Notes from the real GPU run:
- `gpu="A100"` in Modal defaults to A100-40GB and OOMs on 100M fp32 (`batch_days=4, N=32`); `modal_k2.py` was fixed to `gpu="A100-80GB"` (matching DESIGN.md §8) and `train` timeout was fixed from `84h` to Modal's 24h (`86400s`) maximum (multi-day runs resume from Volume checkpoints).
- Peak fp32 VRAM is 73.0 GiB at `batch_days=4, N=32`; for larger `N` in issue #12, `bf16` autocast or smaller `batch_days` will give memory headroom and higher throughput.

### CPU smoke baseline (2 threads, `batch_days=1`)

| Size | N (coins) | chunks/step | s/step | chunks/h (CPU) | body params |
|---|---:|---:|---:|---:|---:|
| 6m | 8 | 10,752 | 36.4 | 1,062,918 | 6,318,080 |
| 25m | 4 | 5,376 | 48.6 | 398,033 | 25,219,072 |
| 100m | 2 | 2,688 | 86.5 | 111,921 | 99,230,208 |

## Chunk counts (real universe, upper bound 96 chunks/coin-day)

From `monthly_universe.parquet` (issue #3, 8,058 coin-months):

| Train window | coin-months | coin-days | chunks (upper) |
|---|---:|---:|---:|
| Round 1 (≤ 2021-12-24) | 1,421 | 43,325 | 4,159,200 |
| Round 2 (≤ 2022-12-24) | 3,026 | 92,148 | 8,846,208 |
| Round 3 (≤ 2023-12-24) | 5,040 | 153,466 | 14,732,736 |

## Full-training cost estimate (from measured A100-80GB throughput)

`estimate_training_cost`: `hours = chunks × epochs / chunks_per_hour × 1.15`
(+15% staging/checkpoint overhead), A100-80GB price from DESIGN.md §8 ($2.69/h).

Because each step processes a 14-day rolling window (`172,032` window-chunks/step =
`12,288` unique decision-day chunks/step × 14), we report both the conservative
**unique decision-day rate** (`9,424,870` unique chunks/h — every coin-day is a
decision day once per epoch) and the raw **window-chunk rate** (`131,948,174`
chunks/h):

| Train window (100m, 1 epoch, A100-80GB) | chunks | Unique-day rate (9.42M/h): hours / USD | Raw window rate (131.9M/h): hours / USD |
|---|---:|---:|---:|
| Round 1 (≤ 2021-12-24) | 4,159,200 | 0.51 h / **$1.37** | 0.04 h / **$0.10** |
| Round 2 (≤ 2022-12-24) | 8,846,208 | 1.08 h / **$2.90** | 0.08 h / **$0.21** |
| Round 3 (≤ 2023-12-24) | 14,732,736 | 1.80 h / **$4.84** | 0.13 h / **$0.35** |
| **All 3 rounds (1 seed, 1 epoch)** | **27,738,144** | **3.38 h / $9.11** | **0.24 h / $0.65** |
| **All 3 rounds × 3 seeds (1 epoch)** | **83,214,432** | **10.15 h / $27.32** | **0.73 h / $1.95** |

Even under the conservative unique-day rate, 10 epochs of Round 1 costs **$13.65**
(right inside DESIGN.md's $3–$15/run estimate and well under the $50 stop-2 ceiling),
and all 3 rounds × 3 seeds fit well under the $150 stop-3 ceiling.

## Post-run cleanup verification

After the GPU smoke run (`ap-RuL570INwLzNKZ5f1AoRVq`) exited:
- `modal run research/phase18/modal_k2.py --stage cleanup_check` → `{"returncode": 0, "open_apps": [], "count": 0}`
- `modal app list` → all `trade-phase18-k2` apps show state `stopped`, `0` tasks.

## What did NOT happen here (plainly)

- **No real-data training yet.** The pretrain loop and GPU smoke ran on synthetic
  tensors of the real window shapes; staging the issue-#3 1-minute corpus into
  pretrain tensors (+targets) is the data stage for issue #12.
