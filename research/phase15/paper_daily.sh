#!/bin/sh
# Daily K1 / K1v2 paper tracking (Phase 15 audit fix, installed via LaunchAgents).
# Guard: tracking starts 2027-01-04 UTC so the 720h+ signal lookback window
# (800 hourly bars fetched) lies entirely after the sealed Final slice
# (ends 2026-11-30). Runs both strategies sequentially; read-only public API.
set -eu
cd /Users/shizuka208/src/trade
today_utc=$(date -u +%F)
if [ "$today_utc" \< "2027-01-04" ]; then
  echo "$(date -u +%FT%TZ) skip: tracking starts 2027-01-04 UTC (today $today_utc)"
  exit 0
fi
for strat in k1_c3_house_static_2x k1v2_adaptive_carry_2x; do
  echo "=== $(date -u +%FT%TZ) paper-step $strat ==="
  .venv/bin/python -m trade paper-step --strategy "$strat" --account 10000 --universe top30_pit >> research/phase15/paper_scheduler.log 2>&1
done
echo "$(date -u +%FT%TZ) done"
