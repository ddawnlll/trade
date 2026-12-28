# Modal training pipeline (issue #11) — measured numbers and owner gate

Code: `src/trade/training/` (`checkpoint.py`, `cost.py`, `pretrain.py`) ·
Modal app: `research/phase18/modal_k2.py` · Tests: `tests/test_phase18_k2_training.py` ·
Check script: `research/phase18/smoke_check.py` (CPU; see below for why no GPU number exists yet)

## What the pipeline guarantees

| Requirement (issue #11) | Where it is coded | How it is proven here |
|---|---|---|
| Resume from where it stopped, fixed seed, never redo finished steps | `save_checkpoint`/`load_checkpoint` store model + AdamW + scheduler + RNG (python/numpy/torch CPU+CUDA) + config + step; batches are a pure function of (seed, step) | `test_interrupted_training_resumes_to_the_same_result`: 2 steps → checkpoint → fresh model/optimizer → 2 more steps == 4 straight steps, **max weight diff 0.0**, loss tail identical |
| Resume never silently continues on wrong run/data | Config/seed/step must match or `ResumeMismatchError`; payload SHA-256 inside the file; truncated file → `CheckpointError` | `test_resume_refuses_wrong_seed_and_wrong_step`, `test_corrupt_checkpoint_fails_closed` |
| Sealed data never enters training | `TrainConfig.train_end_ms` wall at 2025-01-01; dataset refuses decision days ≥ seal | `test_sealed_data_is_refused` |
| Stop itself near the spend ceiling | Mandatory `--max-spend-usd` (`require_spend_ceiling` fails closed without one); measured GPU-seconds per 10 steps go to a Volume ledger; loop stops (`stop_reason="spend_ceiling"`) at ≥90% of cap, warns at ≥75% | `test_spend_ceiling_is_mandatory_and_stops_training` (A100 $2.69/h: 3600 s = $2.69 = 100% of a $2.69 cap → stop) |
| No Modal app left open | Ephemeral `modal run` per stage, timeout on every function (smoke 1800 s, train 84 h, cleanup 300 s), `cleanup_check` stage lists apps | `test_no_open_app_policy_is_declared`, `test_modal_app_file_declares_owner_gate_and_timeouts`; **no app was ever started here** (no Modal run by the agent) |

## Measured throughput (this machine, CPU, real window shapes)

Full windows: `T=14 days × 96 chunks`, `D=128 days`, batch 1 decision day.
Timed with `run_smoke` (1 warmup + 1 timed step, 2 threads); small `N` keeps the
11 GiB machine alive — chunks/step and chunks/h scale ~linearly in `N`.

| Size | N (coins) | chunks/step | s/step | chunks/h (CPU) | body params |
|---|---:|---:|---:|---:|---:|
| 6m | 8 | 10,752 | 36.4 | 1,062,918 | 6,318,080 |
| 25m | 4 | 5,376 | 48.6 | 398,033 | 25,219,072 |
| 100m | 2 | 2,688 | 86.5 | 111,921 | 99,230,208 |

These are **CPU lower bounds** for the GPU numbers, not GPU claims. The A100
smoke (`--stage smoke`) measures the real chunks/h and peak VRAM; until the
owner approves that run, no GPU throughput is stated anywhere in this PR.

## Chunk counts (real universe, upper bound 96 chunks/coin-day)

From `monthly_universe.parquet` (issue #3, 8,058 coin-months):

| Train window | coin-months | coin-days | chunks (upper) |
|---|---:|---:|---:|
| Round 1 (≤ 2021-12-24) | 1,421 | 43,325 | 4,159,200 |
| Round 2 (≤ 2022-12-24) | 3,026 | 92,148 | 8,846,208 |
| Round 3 (≤ 2023-12-24) | 5,040 | 153,466 | 14,732,736 |

Note: the design's ~23.5M chunks are 15-min pieces of the full 353M-minute
corpus; the table above counts each coin-day's 96 daily chunks once per
training pass (one epoch). Multi-epoch training multiplies it.

## Full-training cost estimate (formula + scenarios, not a GPU claim)

`estimate_training_cost`: hours = chunks × epochs / chunks_per_hour × 1.15
(15% staging/checkpoint overhead), prices from DESIGN.md §8 (A100 $2.69/h,
H100 $4.29/h). Round 1, one epoch:

| chunks/h assumed | A100 hours | A100 USD | H100 USD |
|---:|---:|---:|---:|
| 111,921 (measured CPU 100m) | 43 | $115 | $183 |
| 500,000 (illustrative) | 10 | $26 | $41 |
| 2,000,000 (illustrative) | 2 | $6 | $10 |

The 500k/2M rows are **scenarios to size the ceiling**, not measurements; the
agent does not invent a GPU throughput. The owner's smoke run replaces them
with the measured A100 chunks/h, after which the same formula gives the real
estimate. Either way the $50 total ceiling (DESIGN.md stop 2, rounds 1-3
shared with issue #12) is enforced in code before the first step would cross it.

## What did NOT happen here (plainly)

- **No Modal run, no GPU run, no spend.** RULES.md forbids it; the run needs
  the owner. Commands for the owner are at the top of `research/phase18/modal_k2.py`.
- **No real-data training.** The pretrain loop is proven on synthetic tensors;
  staging the issue-#3 1-minute corpus into pretrain tensors (+targets) is the
  data stage the next GPU step needs (see issue #12).
- **No open Modal app exists** because none was started; `cleanup_check`
  verifies this after every owner-approved run.
