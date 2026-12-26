# Phase 9 Literature Memo — RL Post-Training (`PPO` / `GRPO`) for Large Trading Transformers

**Date (UTC):** `2026-12-26`  
**Status:** Design basis for Phase 9 (`~1.01M`-parameter `LargeCrossAssetTradingTransformer`, AMD Radeon RX 7800 XT GPU)  
**Objective Tested:** Honest evaluation of whether enlarging capacity (`251k → ~1.01M` params) plus ArXiv-grounded RL post-training (`PPO` & critic-free `GRPO` with KL-to-reference penalty) can reach `>= +10%/month` net compounded return on Binance USDT-M perpetuals after fees, spread, slippage, funding, rounding, Tier 1 MMR liquidation, and the external `-25%` daily-loss breaker.

---

## 1. Verified ArXiv Literature Anchors

| Paper / System | ArXiv ID | Core Mechanism Adapted for Phase 9 | Key Risk / Failure Mode Warned |
| :--- | :--- | :--- | :--- |
| **FineFT**: *Efficient and Risk-Aware Ensemble RL for Futures Trading* (Dec 2025 / KDD 2026) | [`2512.23773`](https://arxiv.org/abs/2512.23773) | Risk-aware RL specifically tailored to leveraged crypto perpetual futures (`5×+`); conservative regime gating / multiplier routing during tail volatility. | Amplified reward variance under `5×+` leverage destabilizes unconstrained RL and causes catastrophic black-swan blowups. |
| **FLAG-Trader**: *Fusion LLM-Agent with Gradient-based RL for Financial Trading* (Feb 2025) | [`2502.11433`](https://arxiv.org/abs/2502.11433) | Two-stage SFT warm-start followed by gradient-based RL policy post-training anchored against the pre-trained prior. | Unconstrained online RL drifts away from the SFT prior and overfits finite historical price trajectories. |
| **FinRL-DeepSeek**: *LLM-infused Risk-Sensitive RL for Trading Agents* (Feb 2025) | [`2502.07393`](https://arxiv.org/abs/2502.07393) | Risk-sensitive policy-gradient post-training (PPO / GRPO-style relative advantages) balancing Sharpe, drawdown, and transaction penalties. | Raw PnL maximization induces hyperactive turnover and severe drawdowns. |
| **FinRL**: *Automated Stock Trading Library* (Nov 2020) | [`2011.09607`](https://arxiv.org/abs/2011.09607) | Standardized Markov Decision Process (MDP) formulation incorporating positions, account state, cash, and execution frictions. | Ignoring execution friction in the environment creates illusory paper profits. |
| **Trading with the Momentum Transformer** (Dec 2021) | [`2112.08534`](https://arxiv.org/abs/2112.08534) | Attention-based temporal encoder inside a volatility-scaled trend-following framework capturing regime transitions. | Regime-shift sensitivity; requires strict walk-forward / out-of-sample discipline. |
| **Enhanced Momentum with Momentum Transformers** (Dec 2024) | [`2412.12516`](https://arxiv.org/abs/2412.12516) | Scaling attention-based momentum encoders cross-sectionally while controlling turnover and volatility targeting. | Overparameterization on short financial samples increases variance across random seeds. |
| **Deep Momentum Networks** (Apr 2019) | [`1904.04912`](https://arxiv.org/abs/1904.04912) | Joint trend estimation and volatility-normalized position sizing trained directly on risk-adjusted return objectives. | Unregularized end-to-end Sharpe objectives can collapse or overfit sparse regimes. |

*(Additional 2025–2026 search themes verified via arXiv: non-linear market impact & turnover regularization inside RL rewards, Transformer PPO superiority over MLP/LSTM during stressed regimes, CVaR/EVaR/loss-aversion downside penalties, and KL-to-reference regularization in PPO/GRPO to prevent policy collapse.)*

---

## 2. Exact Phase 9 Architecture & RL Post-Training Design

Drawing directly from the literature above and our Phase 8 lesson (unanchored `M9a` overfit by epoch `1–2`, whereas zero-init `M8`-residual `M9b` improved both internal `Val` loss and blind-OOS Sharpe across all 3 seeds):

1. **Enlarged `~1.01M`-Parameter Backbone (`LargeCrossAssetTradingTransformer`):**
   - `d_model = 128`, `n_heads = 4`, `d_ff = 512`, `dropout = 0.25`, `activation = "gelu"`, `norm_first = True`, `L = 64d`, `F = 12` causal daily features, **zero coin ID embedding** (strictly permutation-equivariant across coins).
   - `3` temporal causal self-attention layers (`594,816` params) + `2` cross-asset self-attention layers (`396,544` params, `src_key_padding_mask = ~active_mask`) + `input_proj` (`1,664`) + norms (`512`) → **`993,536` shared backbone params**.
   - Exact RL actor-critic parameter count: **`1,010,820`** params/seed (`state_proj = 512`, `actor_head = 129`, `actor_log_std = 1`, `risk_mult_head = 8,321`, `critic_head = 8,321`). SFT multi-horizon pretrain = **`994,052`** params/seed.

2. **Stage 1 — Frozen SFT Warm-Start (`M10a_1m_sft` = `π_ref`):**
   - Stage 1a: Multi-horizon `H = {1, 3, 7, 14}d` Huber pre-training on internal `Train` (`2021-01-01..2022-04-30`, per-horizon purge `<= 2022-05-02T23:00Z`), early stopped on internal `Val` (`2022-05-03..2022-10-09`, purge `<= 2022-10-10T23:00Z`).
   - Stage 1b: Zero-init residual scalar head over locked `M8_lin8_cal`, trained with differentiable `VolNorm`-aligned `L_log` (`m_cost = 2.0`, `β_res = 0.05`) on contiguous `32d` chronological chunks, early stopped strictly on internal `Val`.
   - Frozen `M10a_1m_sft` serves as the immutable KL reference policy `π_ref` for RL post-training.

3. **Stage 2A — On-Policy Clipped `PPO` (`M10b_1m_ppo`):**
   - State-aware environment (`CryptoPerpTradingEnv`): adds causal portfolio state `(w_prev_i, dd_t, port_vol_ratio_t)` through zero-init `state_proj`, outputs residual signal mean `μ_i` (Gaussian exploration `σ`) **plus** a learned causal risk multiplier `m_t ∈ [0.50, 1.50]` (zero-init final layer → `m_t = 1.0` at step 0), strictly bounded externally by hard `G_max`.
   - Faithful Binance frictions inside the RL env: `VolNorm` sizing, `Davis-Norman` no-trade buffer (`κ_b = 4.0`), `5 bps/side` VIP 0 taker + tier spread + vol-slip, settled 24h funding, and Tier 1 cross-margin liquidation ruin (`-10.0` terminal penalty).
   - Risk-sensitive reward:
     $$r_t = \log(1 + r^{\text{net}}_t) - 0.25 \cdot \max(0, \text{DD}_t - 0.10) - 2.0 \cdot \max(0, -r^{\text{net}}_t)^2$$
   - Clipped PPO (`ε = 0.20`, GAE `γ = 0.99`, `λ = 0.95`, `c_val = 0.5`, `c_ent = 0.005`, **`β_KL = 0.05`** against frozen `π_ref`) on contiguous `64d` `Train` episodes. Best checkpoint selected strictly by deterministic internal `Val` score `LogG - 1.5 · MaxDD`.

4. **Stage 2B — Critic-Free `GRPO` (`M10c_1m_grpo`):**
   - Samples **`G = 8` parallel stochastic rollouts** per `64d` episode on GPU.
   - Episode return: $R(\tau) = \text{LogG}(\tau) - 1.5 \cdot \text{MaxDD}(\tau) - 10.0 \cdot \text{Ruin}(\tau)$.
   - Group-relative normalized advantage: $A_g = (R_g - \mu_G) / (\sigma_G + 10^{-6})$ — eliminates value-function approximation noise (critic-free!).
   - Clipped policy-gradient surrogate (`ε = 0.20`) with exact **`β_KL = 0.05`** KL penalty against frozen `π_ref`. Best checkpoint selected strictly by deterministic internal `Val` score `LogG - 1.5 · MaxDD`.

5. **Reality Check on `>= +10%/month` & Leverage Tiers:**
   - Annualized `>= +10%/mo` compounded equals **`+213.8%/yr`** (`ann_log_growth >= 1.14372/yr`).
   - We honestly evaluate all 3 models across `{1×, 2×, 5×, 8×}` (`8×` = research-only stress tier, `σ_target = 0.96, G_max = 8.0`). Under realistic `10–25 bps` round-trip frictions and crypto tail volatility, pushing to `5×–8×` trades higher expected return directly against severe drawdown / `-30%` gap liquidation ruin risk. Both outcomes are measured and reported transparently.
