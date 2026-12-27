# Modal L40S Smoke & Src-Check Log — Phase 13/14 infrastructure

- **Workspace/profile:** `rippiten23` (Modal CLI 1.7.1, `measured`)
- **GPU:** NVIDIA L40S, 44.44 GB VRAM, capability 8.9 (`measured`)
- **Image:** `debian_slim python3.12 + torch==2.5.1+cu124, numpy, pandas, scikit-learn` (`im-EjClfAjMAa9lho7VozkuQq`)
- **Smoke OK:** app `ap-Y9pcxPbJdlPFobGv7vtQ74`, wall 5.2s; repeat in src-check run wall 7.4s, matmul 5×(16×2048×2048) = 0.105–0.121s
- **Src-check OK:** app `ap-uOerffD4jyAJHuGFxYSjNB`, wall 5.5s — `src/trade` container'a mount edildi, import + param assert:
  - Looped MH params **9,376,390** == expected ✓
  - Looped RL params **9,425,796** == expected ✓
  - Forward shapes: pred `[2,4,4]`, aux `[2,4,2]` ✓
- **Incident:** app `ap-cGhqub0tdkBNX28WTtxwnv` (ephemeral) crashed-looping on `parents[2]` IndexError in container (`__file__=/root/modal_app.py`); fixed with guard; local client timed out at 1200s and was killed. Estimated wasted L40S allocation: minutes-scale (crash-loop containers fail fast; `assumed` <$1, kesin Modal faturası workspace dashboard).
- **Cost accounting:** successful runs are seconds-scale on L40S; total goal ceiling ~$50 tracked per-run in phase reports. Apps stop on completion (`Stopping app - local entrypoint completed`).
