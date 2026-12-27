# Phase 14 Looped-10M Verification Report

- PASS  `prereg_sha256_match`  05F5AC6F79101341
- PASS  `amendment1_exists`  
- PASS  `pretrain_gate_all_seeds`  {'20261221': 0.3437, '20261222': 0.3492, '20261223': 0.3429}
- PASS  `sft_gate_all_seeds`  {'20261221': -0.000933, '20261222': -0.000914, '20261223': -0.000831}
- PASS  `param_counts_locked`  
- PASS  `npz_keys`  ['sig_L10a_sft', 'sig_L10b_rl', 'rm_L10b_rl', 'day_ts_ms', 'symbols']
- PASS  `npz_shapes`  
- PASS  `npz_day_ts_monotonic_sealed`  max_day_ts=1702771200000
- PASS  `npz_signal_range`  
- PASS  `backtest_variants_present`  
- PASS  `anchors_match_phase13`  
- PASS  `gate_10pct_consistent`  {'k1_c3_house_static': 1.99, 'k1_c3_house_static_2x': 3.8, 'looped10m_sft': 1.47, 'looped10m_sft_2x': 2.95, 'looped10m_rl': 1.45, 'looped10m_rl_2x': 2.88}
- PASS  `panel_sealed`  max=1702854000000
- PASS  `causality_perturbation_delta0`  delta=0.0
- PASS  `independent_rerun_looped_sft_pnl`  rerun=2296.5249 stored=2296.5249

**15/15 PASS**
