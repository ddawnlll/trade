# Phase 13 Verification Report

- PASS  `prereg_sha256_match`  595E04698F94BD91
- PASS  `anchor_sel_1x_within_5pct_phase12`  3214.54 vs 3242.59
- PASS  `anchor_sel_2x_within_5pct_phase12`  6967.85 vs 7148.86
- PASS  `dataset_counts`  {'n_pretrain_episodes_closed': 1889, 'n_train': 1511, 'n_val': 377}
- PASS  `logreg_killed_degenerate_gate`  gate_frac=0.0080
- PASS  `hgb_killed_nonpos_spearman`  spearman=-0.0187
- PASS  `no_selection_look_after_kill`  
- PASS  `recon_pretrain_warn_only`  rel_diff=0.116 (WARN if >5%)
- PASS  `recon_selection_warn_only`  rel_diff=0.121 (WARN if >5%)
- PASS  `panel_sealed`  max_open_time_ms=1702854000000

**10/10 PASS** — WARN: episode reconstruction diff >5% (disclosed in report).
