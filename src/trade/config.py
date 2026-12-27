"""Immutable configuration dataclasses and strategy presets for ``trade``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from trade.risk.stops import StopConfig

# Hard safety constant: live order placement is permanently disabled in this package.
LIVE_ORDERS_DISABLED: bool = True

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_PANEL_DIR: Path = REPO_ROOT / "data" / "unsealed_panel"
DEFAULT_PAPER_DIR: Path = REPO_ROOT / "data" / "paper"
DEFAULT_T4_CHECKPOINT: Path = REPO_ROOT / "research" / "phase6" / "checkpoints" / "t4_residual.pt"
DEFAULT_T4_SCALER: Path = REPO_ROOT / "research" / "phase6" / "checkpoints" / "scaler_pretrain.json"
DEFAULT_M5_WEIGHTS: Path = REPO_ROOT / "research" / "phase7" / "checkpoints" / "m5_lin8.json"
DEFAULT_PHASE7_SIGNALS: Path = REPO_ROOT / "research" / "phase7" / "checkpoints" / "signals_phase7.npz"
DEFAULT_M8_WEIGHTS: Path = REPO_ROOT / "research" / "phase8" / "checkpoints" / "m8_lin8_cal.json"
DEFAULT_PHASE8_SIGNALS: Path = REPO_ROOT / "research" / "phase8" / "checkpoints" / "signals_phase8.npz"
DEFAULT_PHASE9_SIGNALS: Path = REPO_ROOT / "research" / "phase9" / "checkpoints" / "signals_phase9.npz"
DEFAULT_PHASE11_SIGNALS: Path = REPO_ROOT / "research" / "phase11" / "checkpoints" / "signals_phase11.npz"
DEFAULT_PHASE12_SIGNALS: Path = REPO_ROOT / "research" / "phase12" / "checkpoints" / "signals_phase12.npz"
DEFAULT_PHASE13_GATE_LOGREG: Path = REPO_ROOT / "research" / "phase13" / "checkpoints" / "gate_logreg.npz"
DEFAULT_PHASE13_GATE_HGB: Path = REPO_ROOT / "research" / "phase13" / "checkpoints" / "gate_hgb.npz"
DEFAULT_PHASE14_SIGNALS: Path = REPO_ROOT / "research" / "phase14" / "checkpoints" / "signals_phase14.npz"

UniverseName = Literal["top30_pit", "alt5_pit_nosurv"]
SliceName = Literal["pretrain", "selection"]


@dataclass(frozen=True)
class StrategyConfig:
    """Locked strategy hyperparameters (daily 00:00 UTC rebalance)."""

    name: str
    signal_family: Literal[
        "e6", "n4_btcspill", "s1_e6_btc", "t4_xf_res",
        "m5_lin8", "m6a_dmtf", "m6b_dmtf", "m6c_dmtf",
        "m8_lin8_cal", "m9a_xasset", "m9b_xasset",
        "m10a_1m_sft", "m10b_1m_ppo", "m10c_1m_grpo",
        "c1_carry72", "c2_carry168", "c3_ortho_n4_carry", "c4_ortho_m10b_carry",
        "h1_house_rule", "h2_house_lgbm", "h3_house_sft", "h4_house_ppo",
        "k1_c3_house_static", "k2_c3_intervals_ppo", "k3_c3_full_ppo", "k4_c3_full_ppo_nocppi",
        "meta13_logreg", "meta13_hgb", "looped10m_sft", "looped10m_rl", "k1v2_adaptive_carry",
    ]
    sigma_target: float = 0.12
    g_max: float = 1.0
    lambda_cov: float = 0.10
    kappa_b: float = 4.0
    exec_slice_frac: float = 1.0  # fraction of a non-forced rebalance delta executed per day (Phase 15 Step 3)
    sigma_ann_floor: float = 0.10
    checkpoint_path: Path | None = None
    scaler_path: Path | None = None
    stop_config: StopConfig | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not (0.0 < self.sigma_target <= 2.0):
            raise ValueError(f"sigma_target must be in (0, 2.0], got {self.sigma_target}")
        if not (0.0 < self.g_max <= 10.0):
            raise ValueError(f"g_max must be in (0, 10.0], got {self.g_max}")
        if not (0.0 <= self.lambda_cov <= 1.0):
            raise ValueError(f"lambda_cov must be in [0, 1], got {self.lambda_cov}")
        if self.kappa_b < 0.0:
            raise ValueError(f"kappa_b must be >= 0, got {self.kappa_b}")
        if not (0.0 < self.exec_slice_frac <= 1.0):
            raise ValueError(f"exec_slice_frac must be in (0, 1], got {self.exec_slice_frac}")


@dataclass(frozen=True)
class AccountConfig:
    """Account sizing and point-in-time universe choice."""

    account_size_usdt: float = 100.0
    universe: UniverseName = "alt5_pit_nosurv"

    def __post_init__(self) -> None:
        if self.account_size_usdt <= 0.0:
            raise ValueError(f"account_size_usdt must be > 0, got {self.account_size_usdt}")
        if self.universe not in ("top30_pit", "alt5_pit_nosurv"):
            raise ValueError(f"Unsupported universe: {self.universe!r}")


def default_universe_for_account(account_size_usdt: float) -> UniverseName:
    """Canonical universe mapping: $100 -> alt5_pit_nosurv, >= $500 -> top30_pit."""
    return "alt5_pit_nosurv" if account_size_usdt < 500.0 else "top30_pit"


@dataclass(frozen=True)
class RiskConfig:
    """External risk controls enforced outside every signal model."""

    daily_loss_breaker_frac: float = 0.25
    mmr_btc_eth: float = 0.005
    mmr_alt: float = 0.010
    liq_clearance_fee: float = 0.005
    manual_reset_required: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < self.daily_loss_breaker_frac < 1.0):
            raise ValueError("daily_loss_breaker_frac must be in (0, 1)")
        if not (0.0 <= self.mmr_btc_eth < 1.0 and 0.0 <= self.mmr_alt < 1.0):
            raise ValueError("MMR values must be in [0, 1)")
        if not (0.0 <= self.liq_clearance_fee < 1.0):
            raise ValueError("liq_clearance_fee must be in [0, 1)")


@dataclass(frozen=True)
class CostConfig:
    """Binance USDS-M VIP 0 cost model (sourced; no BNB discount)."""

    taker_fee: float = 0.0005  # 5.0 bps per side (VIP 0)
    maker_fee: float = 0.0002  # 2.0 bps per side (VIP 0)
    k_vol_slip: float = 0.05   # vol-scaled slippage coefficient
    cost_mult: float = 1.0     # 1.0 = taker_1x, 2.0 = taker_2x, etc.
    fixed_monthly_usdt: float = 0.0
    size_slip_coef: float = 0.0       # order-size slippage coefficient (0 disables; Phase 15 Step 3)
    size_slip_ref_usdt: float = 100_000.0  # reference notional for size-dependent slip scaling

    def __post_init__(self) -> None:
        if self.taker_fee < 0.0 or self.maker_fee < 0.0:
            raise ValueError("Fee rates must be >= 0")
        if self.cost_mult <= 0.0:
            raise ValueError("cost_mult must be > 0")
        if self.fixed_monthly_usdt < 0.0:
            raise ValueError("fixed_monthly_usdt must be >= 0")
        if self.size_slip_coef < 0.0:
            raise ValueError("size_slip_coef must be >= 0")
        if self.size_slip_ref_usdt <= 0.0:
            raise ValueError("size_slip_ref_usdt must be > 0")


@dataclass(frozen=True)
class BacktestConfig:
    """Complete backtest execution configuration."""

    strategy: StrategyConfig
    account: AccountConfig
    slice_name: SliceName = "selection"
    risk: RiskConfig = RiskConfig()
    cost: CostConfig = CostConfig()
    panel_dir: Path = DEFAULT_PANEL_DIR
    mc_seed: int = 20260603
    n_mc_paths: int = 10_000
    skip_mc: bool = False


_PRESETS: dict[str, StrategyConfig] = {
    "p1_e6": StrategyConfig(
        name="p1_e6",
        signal_family="e6",
        sigma_target=0.12,
        g_max=1.0,
        description="Frozen primary 1x vol-normalized TSMOM (E6, <=1x gross, LOW_DSR_UNVALIDATED).",
    ),
    "l3_e6_5x": StrategyConfig(
        name="l3_e6_5x",
        signal_family="e6",
        sigma_target=0.60,
        g_max=5.0,
        description="5x research variant of E6 (high DD/P30 risk; NOT primary <=1x).",
    ),
    "n4_btcspill": StrategyConfig(
        name="n4_btcspill",
        signal_family="n4_btcspill",
        sigma_target=0.12,
        g_max=1.0,
        description="1x BTC->altcoin spillover + downside correlation haircut (Phase 6A).",
    ),
    "n4_btcspill_5x": StrategyConfig(
        name="n4_btcspill_5x",
        signal_family="n4_btcspill",
        sigma_target=0.60,
        g_max=5.0,
        description="5x research variant of N4 BTC->altcoin spillover (high DD/P30 risk).",
    ),
    "s1_e6_btc": StrategyConfig(
        name="s1_e6_btc",
        signal_family="s1_e6_btc",
        sigma_target=0.12,
        g_max=1.0,
        description="1x simple 0.65*E6 + 0.35*s_BTC blend (post-hoc ablation benchmark).",
    ),
    "s1_e6_btc_5x": StrategyConfig(
        name="s1_e6_btc_5x",
        signal_family="s1_e6_btc",
        sigma_target=0.60,
        g_max=5.0,
        description="5x simple 0.65*E6 + 0.35*s_BTC blend (post-hoc ablation benchmark).",
    ),
    "t4_xf_res": StrategyConfig(
        name="t4_xf_res",
        signal_family="t4_xf_res",
        sigma_target=0.12,
        g_max=1.0,
        checkpoint_path=DEFAULT_T4_CHECKPOINT,
        scaler_path=DEFAULT_T4_SCALER,
        description="1x zero-init E6-residual PyTorch Causal Transformer (Phase 6B).",
    ),
    "t4_xf_res_5x": StrategyConfig(
        name="t4_xf_res_5x",
        signal_family="t4_xf_res",
        sigma_target=0.60,
        g_max=5.0,
        checkpoint_path=DEFAULT_T4_CHECKPOINT,
        scaler_path=DEFAULT_T4_SCALER,
        description="5x zero-init E6-residual PyTorch Causal Transformer (Phase 6B).",
    ),
    "s1_e6_btc_2x": StrategyConfig(
        name="s1_e6_btc_2x",
        signal_family="s1_e6_btc",
        sigma_target=0.24,
        g_max=2.0,
        description="2x simple 0.65*E6 + 0.35*s_BTC blend (post-hoc ablation benchmark).",
    ),
    "m5_lin8": StrategyConfig(
        name="m5_lin8",
        signal_family="m5_lin8",
        sigma_target=0.12,
        g_max=1.0,
        checkpoint_path=DEFAULT_M5_WEIGHTS,
        description="1x 8-param zero-intercept VolNorm-aligned L_log meta-factor model (Phase 7).",
    ),
    "m5_lin8_2x": StrategyConfig(
        name="m5_lin8_2x",
        signal_family="m5_lin8",
        sigma_target=0.24,
        g_max=2.0,
        checkpoint_path=DEFAULT_M5_WEIGHTS,
        description="2x 8-param zero-intercept meta-factor model (Phase 7).",
    ),
    "m5_lin8_5x": StrategyConfig(
        name="m5_lin8_5x",
        signal_family="m5_lin8",
        sigma_target=0.60,
        g_max=5.0,
        checkpoint_path=DEFAULT_M5_WEIGHTS,
        description="5x 8-param zero-intercept meta-factor model (Phase 7 research).",
    ),
    "m6a_dmtf": StrategyConfig(
        name="m6a_dmtf",
        signal_family="m6a_dmtf",
        sigma_target=0.12,
        g_max=1.0,
        checkpoint_path=DEFAULT_PHASE7_SIGNALS,
        description="1x 3-seed daily L=32d Momentum-Transformer pre-trained (Phase 7).",
    ),
    "m6a_dmtf_2x": StrategyConfig(
        name="m6a_dmtf_2x",
        signal_family="m6a_dmtf",
        sigma_target=0.24,
        g_max=2.0,
        checkpoint_path=DEFAULT_PHASE7_SIGNALS,
        description="2x 3-seed daily L=32d Momentum-Transformer pre-trained (Phase 7).",
    ),
    "m6a_dmtf_5x": StrategyConfig(
        name="m6a_dmtf_5x",
        signal_family="m6a_dmtf",
        sigma_target=0.60,
        g_max=5.0,
        checkpoint_path=DEFAULT_PHASE7_SIGNALS,
        description="5x 3-seed daily L=32d Momentum-Transformer pre-trained (Phase 7 research).",
    ),
    "m6b_dmtf": StrategyConfig(
        name="m6b_dmtf",
        signal_family="m6b_dmtf",
        sigma_target=0.12,
        g_max=1.0,
        checkpoint_path=DEFAULT_PHASE7_SIGNALS,
        description="1x 3-seed zero-init M5-residual daily MTF post-trained (Phase 7).",
    ),
    "m6b_dmtf_2x": StrategyConfig(
        name="m6b_dmtf_2x",
        signal_family="m6b_dmtf",
        sigma_target=0.24,
        g_max=2.0,
        checkpoint_path=DEFAULT_PHASE7_SIGNALS,
        description="2x 3-seed zero-init M5-residual daily MTF post-trained (Phase 7).",
    ),
    "m6b_dmtf_5x": StrategyConfig(
        name="m6b_dmtf_5x",
        signal_family="m6b_dmtf",
        sigma_target=0.60,
        g_max=5.0,
        checkpoint_path=DEFAULT_PHASE7_SIGNALS,
        description="5x 3-seed zero-init M5-residual daily MTF post-trained (Phase 7 research).",
    ),
    "m6c_dmtf": StrategyConfig(
        name="m6c_dmtf",
        signal_family="m6c_dmtf",
        sigma_target=0.12,
        g_max=1.0,
        checkpoint_path=DEFAULT_PHASE7_SIGNALS,
        description="1x 3-seed contiguous weekly continual + SBS daily MTF (Phase 7).",
    ),
    "m6c_dmtf_2x": StrategyConfig(
        name="m6c_dmtf_2x",
        signal_family="m6c_dmtf",
        sigma_target=0.24,
        g_max=2.0,
        checkpoint_path=DEFAULT_PHASE7_SIGNALS,
        description="2x 3-seed contiguous weekly continual + SBS daily MTF (Phase 7).",
    ),
    "m6c_dmtf_5x": StrategyConfig(
        name="m6c_dmtf_5x",
        signal_family="m6c_dmtf",
        sigma_target=0.60,
        g_max=5.0,
        checkpoint_path=DEFAULT_PHASE7_SIGNALS,
        description="5x 3-seed contiguous weekly continual + SBS daily MTF (Phase 7 research).",
    ),
    "m8_lin8_cal": StrategyConfig(
        name="m8_lin8_cal",
        signal_family="m8_lin8_cal",
        sigma_target=0.12,
        g_max=1.0,
        checkpoint_path=DEFAULT_M8_WEIGHTS,
        description="1x 8-param calibrated zero-intercept meta-factor model (Phase 8 internal early stop).",
    ),
    "m8_lin8_cal_2x": StrategyConfig(
        name="m8_lin8_cal_2x",
        signal_family="m8_lin8_cal",
        sigma_target=0.24,
        g_max=2.0,
        checkpoint_path=DEFAULT_M8_WEIGHTS,
        description="2x 8-param calibrated zero-intercept meta-factor model (Phase 8).",
    ),
    "m8_lin8_cal_5x": StrategyConfig(
        name="m8_lin8_cal_5x",
        signal_family="m8_lin8_cal",
        sigma_target=0.60,
        g_max=5.0,
        checkpoint_path=DEFAULT_M8_WEIGHTS,
        description="5x 8-param calibrated zero-intercept meta-factor model (Phase 8 research).",
    ),
    "m9a_xasset": StrategyConfig(
        name="m9a_xasset",
        signal_family="m9a_xasset",
        sigma_target=0.12,
        g_max=1.0,
        checkpoint_path=DEFAULT_PHASE8_SIGNALS,
        description="1x 3-seed ~251k-param GPU Cross-Asset Transformer pre-trained (Phase 8).",
    ),
    "m9a_xasset_2x": StrategyConfig(
        name="m9a_xasset_2x",
        signal_family="m9a_xasset",
        sigma_target=0.24,
        g_max=2.0,
        checkpoint_path=DEFAULT_PHASE8_SIGNALS,
        description="2x 3-seed ~251k-param GPU Cross-Asset Transformer pre-trained (Phase 8).",
    ),
    "m9a_xasset_5x": StrategyConfig(
        name="m9a_xasset_5x",
        signal_family="m9a_xasset",
        sigma_target=0.60,
        g_max=5.0,
        checkpoint_path=DEFAULT_PHASE8_SIGNALS,
        description="5x 3-seed ~251k-param GPU Cross-Asset Transformer pre-trained (Phase 8 research).",
    ),
    "m9b_xasset": StrategyConfig(
        name="m9b_xasset",
        signal_family="m9b_xasset",
        sigma_target=0.12,
        g_max=1.0,
        checkpoint_path=DEFAULT_PHASE8_SIGNALS,
        description="1x 3-seed ~251k-param GPU zero-init M8-residual Cross-Asset Transformer (Phase 8).",
    ),
    "m9b_xasset_2x": StrategyConfig(
        name="m9b_xasset_2x",
        signal_family="m9b_xasset",
        sigma_target=0.24,
        g_max=2.0,
        checkpoint_path=DEFAULT_PHASE8_SIGNALS,
        description="2x 3-seed ~251k-param GPU zero-init M8-residual Cross-Asset Transformer (Phase 8).",
    ),
    "m9b_xasset_5x": StrategyConfig(
        name="m9b_xasset_5x",
        signal_family="m9b_xasset",
        sigma_target=0.60,
        g_max=5.0,
        checkpoint_path=DEFAULT_PHASE8_SIGNALS,
        description="5x 3-seed ~251k-param GPU zero-init M8-residual Cross-Asset Transformer (Phase 8 research).",
    ),
    "m10a_1m_sft": StrategyConfig(
        name="m10a_1m_sft",
        signal_family="m10a_1m_sft",
        sigma_target=0.12,
        g_max=1.0,
        checkpoint_path=DEFAULT_PHASE9_SIGNALS,
        description="1x 3-seed ~1.01M-param GPU LargeCrossAssetTransformer SFT warm-start (Phase 9).",
    ),
    "m10a_1m_sft_2x": StrategyConfig(
        name="m10a_1m_sft_2x",
        signal_family="m10a_1m_sft",
        sigma_target=0.24,
        g_max=2.0,
        checkpoint_path=DEFAULT_PHASE9_SIGNALS,
        description="2x 3-seed ~1.01M-param GPU LargeCrossAssetTransformer SFT warm-start (Phase 9).",
    ),
    "m10a_1m_sft_5x": StrategyConfig(
        name="m10a_1m_sft_5x",
        signal_family="m10a_1m_sft",
        sigma_target=0.60,
        g_max=5.0,
        checkpoint_path=DEFAULT_PHASE9_SIGNALS,
        description="5x 3-seed ~1.01M-param GPU LargeCrossAssetTransformer SFT warm-start (Phase 9 research).",
    ),
    "m10a_1m_sft_8x": StrategyConfig(
        name="m10a_1m_sft_8x",
        signal_family="m10a_1m_sft",
        sigma_target=0.96,
        g_max=8.0,
        checkpoint_path=DEFAULT_PHASE9_SIGNALS,
        description="8x 3-seed ~1.01M-param GPU LargeCrossAssetTransformer SFT stress tier (Phase 9 research-only).",
    ),
    "m10b_1m_ppo": StrategyConfig(
        name="m10b_1m_ppo",
        signal_family="m10b_1m_ppo",
        sigma_target=0.12,
        g_max=1.0,
        checkpoint_path=DEFAULT_PHASE9_SIGNALS,
        description="1x 3-seed ~1.01M-param GPU PPO-post-trained LargeCrossAssetTransformer (Phase 9).",
    ),
    "m10b_1m_ppo_2x": StrategyConfig(
        name="m10b_1m_ppo_2x",
        signal_family="m10b_1m_ppo",
        sigma_target=0.24,
        g_max=2.0,
        checkpoint_path=DEFAULT_PHASE9_SIGNALS,
        description="2x 3-seed ~1.01M-param GPU PPO-post-trained LargeCrossAssetTransformer (Phase 9).",
    ),
    "m10b_1m_ppo_5x": StrategyConfig(
        name="m10b_1m_ppo_5x",
        signal_family="m10b_1m_ppo",
        sigma_target=0.60,
        g_max=5.0,
        checkpoint_path=DEFAULT_PHASE9_SIGNALS,
        description="5x 3-seed ~1.01M-param GPU PPO-post-trained LargeCrossAssetTransformer (Phase 9 research).",
    ),
    "m10b_1m_ppo_8x": StrategyConfig(
        name="m10b_1m_ppo_8x",
        signal_family="m10b_1m_ppo",
        sigma_target=0.96,
        g_max=8.0,
        checkpoint_path=DEFAULT_PHASE9_SIGNALS,
        description="8x 3-seed ~1.01M-param GPU PPO-post-trained stress tier (Phase 9 research-only).",
    ),
    "m10c_1m_grpo": StrategyConfig(
        name="m10c_1m_grpo",
        signal_family="m10c_1m_grpo",
        sigma_target=0.12,
        g_max=1.0,
        checkpoint_path=DEFAULT_PHASE9_SIGNALS,
        description="1x 3-seed ~1.01M-param GPU GRPO-post-trained LargeCrossAssetTransformer (Phase 9).",
    ),
    "m10c_1m_grpo_2x": StrategyConfig(
        name="m10c_1m_grpo_2x",
        signal_family="m10c_1m_grpo",
        sigma_target=0.24,
        g_max=2.0,
        checkpoint_path=DEFAULT_PHASE9_SIGNALS,
        description="2x 3-seed ~1.01M-param GPU GRPO-post-trained LargeCrossAssetTransformer (Phase 9).",
    ),
    "m10c_1m_grpo_5x": StrategyConfig(
        name="m10c_1m_grpo_5x",
        signal_family="m10c_1m_grpo",
        sigma_target=0.60,
        g_max=5.0,
        checkpoint_path=DEFAULT_PHASE9_SIGNALS,
        description="5x 3-seed ~1.01M-param GPU GRPO-post-trained LargeCrossAssetTransformer (Phase 9 research).",
    ),
    "m10c_1m_grpo_8x": StrategyConfig(
        name="m10c_1m_grpo_8x",
        signal_family="m10c_1m_grpo",
        sigma_target=0.96,
        g_max=8.0,
        checkpoint_path=DEFAULT_PHASE9_SIGNALS,
        description="8x 3-seed ~1.01M-param GPU GRPO-post-trained stress tier (Phase 9 research-only).",
    ),
    "c1_carry72": StrategyConfig(name="c1_carry72", signal_family="c1_carry72", sigma_target=0.12, g_max=1.0, description="1x 72h CS funding carry + basis + squeeze veto (Phase 10, 0 ML params)."),
    "c1_carry72_2x": StrategyConfig(name="c1_carry72_2x", signal_family="c1_carry72", sigma_target=0.24, g_max=2.0, description="2x 72h CS funding carry + basis + squeeze veto (Phase 10)."),
    "c1_carry72_5x": StrategyConfig(name="c1_carry72_5x", signal_family="c1_carry72", sigma_target=0.60, g_max=5.0, description="5x 72h CS funding carry + basis + squeeze veto (Phase 10 research)."),
    "c1_carry72_8x": StrategyConfig(name="c1_carry72_8x", signal_family="c1_carry72", sigma_target=0.96, g_max=8.0, description="8x 72h CS funding carry stress tier (Phase 10 research-only)."),
    "c2_carry168": StrategyConfig(name="c2_carry168", signal_family="c2_carry168", sigma_target=0.12, g_max=1.0, description="1x 168h CS funding carry + basis + squeeze veto (Phase 10, 0 ML params)."),
    "c2_carry168_2x": StrategyConfig(name="c2_carry168_2x", signal_family="c2_carry168", sigma_target=0.24, g_max=2.0, description="2x 168h CS funding carry + basis + squeeze veto (Phase 10)."),
    "c2_carry168_5x": StrategyConfig(name="c2_carry168_5x", signal_family="c2_carry168", sigma_target=0.60, g_max=5.0, description="5x 168h CS funding carry + basis + squeeze veto (Phase 10 research)."),
    "c2_carry168_8x": StrategyConfig(name="c2_carry168_8x", signal_family="c2_carry168", sigma_target=0.96, g_max=8.0, description="8x 168h CS funding carry stress tier (Phase 10 research-only)."),
    "c3_ortho_n4_carry": StrategyConfig(name="c3_ortho_n4_carry", signal_family="c3_ortho_n4_carry", sigma_target=0.12, g_max=1.0, description="1x 0.50*N4 + 0.50*Carry168_CS + Top-K=3 small acct (Phase 10, 0 ML params)."),
    "c3_ortho_n4_carry_2x": StrategyConfig(name="c3_ortho_n4_carry_2x", signal_family="c3_ortho_n4_carry", sigma_target=0.24, g_max=2.0, description="2x 0.50*N4 + 0.50*Carry168_CS + Top-K=3 small acct (Phase 10)."),
    "c3_ortho_n4_carry_5x": StrategyConfig(name="c3_ortho_n4_carry_5x", signal_family="c3_ortho_n4_carry", sigma_target=0.60, g_max=5.0, description="5x 0.50*N4 + 0.50*Carry168_CS + Top-K=3 small acct (Phase 10 research)."),
    "c3_ortho_n4_carry_8x": StrategyConfig(name="c3_ortho_n4_carry_8x", signal_family="c3_ortho_n4_carry", sigma_target=0.96, g_max=8.0, description="8x 0.50*N4 + 0.50*Carry168_CS stress tier (Phase 10 research-only)."),
    "c4_ortho_m10b_carry": StrategyConfig(name="c4_ortho_m10b_carry", signal_family="c4_ortho_m10b_carry", sigma_target=0.12, g_max=1.0, checkpoint_path=DEFAULT_PHASE9_SIGNALS, description="1x 0.50*M10b_PPO + 0.50*Carry168_CS + Top-K=3 small acct (Phase 10)."),
    "c4_ortho_m10b_carry_2x": StrategyConfig(name="c4_ortho_m10b_carry_2x", signal_family="c4_ortho_m10b_carry", sigma_target=0.24, g_max=2.0, checkpoint_path=DEFAULT_PHASE9_SIGNALS, description="2x 0.50*M10b_PPO + 0.50*Carry168_CS + Top-K=3 small acct (Phase 10)."),
    "c4_ortho_m10b_carry_5x": StrategyConfig(name="c4_ortho_m10b_carry_5x", signal_family="c4_ortho_m10b_carry", sigma_target=0.60, g_max=5.0, checkpoint_path=DEFAULT_PHASE9_SIGNALS, description="5x 0.50*M10b_PPO + 0.50*Carry168_CS + Top-K=3 small acct (Phase 10 research)."),
    "c4_ortho_m10b_carry_8x": StrategyConfig(name="c4_ortho_m10b_carry_8x", signal_family="c4_ortho_m10b_carry", sigma_target=0.96, g_max=8.0, checkpoint_path=DEFAULT_PHASE9_SIGNALS, description="8x 0.50*M10b_PPO + 0.50*Carry168_CS stress tier (Phase 10 research-only)."),
    "h1_house_rule": StrategyConfig(name="h1_house_rule", signal_family="h1_house_rule", sigma_target=0.12, g_max=1.0, stop_config=StopConfig(net_cap=1.0, abstention_thresh=0.25), description="1x Phase 11 House Rule (C3+abstain+asym SL/trail+CPPI+net cap, 0 ML)."),
    "h1_house_rule_2x": StrategyConfig(name="h1_house_rule_2x", signal_family="h1_house_rule", sigma_target=0.24, g_max=2.0, stop_config=StopConfig(net_cap=1.0, abstention_thresh=0.25), description="2x Phase 11 House Rule (net_cap=1.0, 0 ML)."),
    "h1_house_rule_3x": StrategyConfig(name="h1_house_rule_3x", signal_family="h1_house_rule", sigma_target=0.36, g_max=3.0, stop_config=StopConfig(net_cap=1.5, abstention_thresh=0.25), description="3x Phase 11 House Rule (net_cap=1.5, 0 ML)."),
    "h1_house_rule_5x": StrategyConfig(name="h1_house_rule_5x", signal_family="h1_house_rule", sigma_target=0.60, g_max=5.0, stop_config=StopConfig(net_cap=1.5, abstention_thresh=0.25), description="5x Phase 11 House Rule (net_cap=1.5, 0 ML)."),
    "h2_house_lgbm": StrategyConfig(name="h2_house_lgbm", signal_family="h2_house_lgbm", sigma_target=0.12, g_max=1.0, checkpoint_path=DEFAULT_PHASE11_SIGNALS, stop_config=StopConfig(net_cap=1.0), description="1x Phase 11 3-seed bagged LightGBM asymmetric-stop House."),
    "h2_house_lgbm_2x": StrategyConfig(name="h2_house_lgbm_2x", signal_family="h2_house_lgbm", sigma_target=0.24, g_max=2.0, checkpoint_path=DEFAULT_PHASE11_SIGNALS, stop_config=StopConfig(net_cap=1.0), description="2x Phase 11 3-seed bagged LightGBM asymmetric-stop House."),
    "h2_house_lgbm_3x": StrategyConfig(name="h2_house_lgbm_3x", signal_family="h2_house_lgbm", sigma_target=0.36, g_max=3.0, checkpoint_path=DEFAULT_PHASE11_SIGNALS, stop_config=StopConfig(net_cap=1.5), description="3x Phase 11 3-seed bagged LightGBM asymmetric-stop House."),
    "h2_house_lgbm_5x": StrategyConfig(name="h2_house_lgbm_5x", signal_family="h2_house_lgbm", sigma_target=0.60, g_max=5.0, checkpoint_path=DEFAULT_PHASE11_SIGNALS, stop_config=StopConfig(net_cap=1.5), description="5x Phase 11 3-seed bagged LightGBM asymmetric-stop House."),
    "h3_house_sft": StrategyConfig(name="h3_house_sft", signal_family="h3_house_sft", sigma_target=0.12, g_max=1.0, checkpoint_path=DEFAULT_PHASE11_SIGNALS, stop_config=StopConfig(net_cap=1.0), description="1x Phase 11 ~1.00M-param GPU Leverage-Conditioned SFT House."),
    "h3_house_sft_2x": StrategyConfig(name="h3_house_sft_2x", signal_family="h3_house_sft", sigma_target=0.24, g_max=2.0, checkpoint_path=DEFAULT_PHASE11_SIGNALS, stop_config=StopConfig(net_cap=1.0), description="2x Phase 11 ~1.00M-param GPU Leverage-Conditioned SFT House."),
    "h3_house_sft_3x": StrategyConfig(name="h3_house_sft_3x", signal_family="h3_house_sft", sigma_target=0.36, g_max=3.0, checkpoint_path=DEFAULT_PHASE11_SIGNALS, stop_config=StopConfig(net_cap=1.5), description="3x Phase 11 ~1.00M-param GPU Leverage-Conditioned SFT House."),
    "h3_house_sft_5x": StrategyConfig(name="h3_house_sft_5x", signal_family="h3_house_sft", sigma_target=0.60, g_max=5.0, checkpoint_path=DEFAULT_PHASE11_SIGNALS, stop_config=StopConfig(net_cap=1.5), description="5x Phase 11 ~1.00M-param GPU Leverage-Conditioned SFT House."),
    "h4_house_ppo": StrategyConfig(name="h4_house_ppo", signal_family="h4_house_ppo", sigma_target=0.12, g_max=1.0, checkpoint_path=DEFAULT_PHASE11_SIGNALS, stop_config=StopConfig(net_cap=1.0), description="1x Phase 11 ~1.01M-param GPU HousePPO asymmetric-stop RL."),
    "h4_house_ppo_2x": StrategyConfig(name="h4_house_ppo_2x", signal_family="h4_house_ppo", sigma_target=0.24, g_max=2.0, checkpoint_path=DEFAULT_PHASE11_SIGNALS, stop_config=StopConfig(net_cap=1.0), description="2x Phase 11 ~1.01M-param GPU HousePPO asymmetric-stop RL."),
    "h4_house_ppo_3x": StrategyConfig(name="h4_house_ppo_3x", signal_family="h4_house_ppo", sigma_target=0.36, g_max=3.0, checkpoint_path=DEFAULT_PHASE11_SIGNALS, stop_config=StopConfig(net_cap=1.5), description="3x Phase 11 ~1.01M-param GPU HousePPO asymmetric-stop RL."),
    "h4_house_ppo_5x": StrategyConfig(name="h4_house_ppo_5x", signal_family="h4_house_ppo", sigma_target=0.60, g_max=5.0, checkpoint_path=DEFAULT_PHASE11_SIGNALS, stop_config=StopConfig(net_cap=1.5), description="5x Phase 11 ~1.01M-param GPU HousePPO asymmetric-stop RL."),
    "k1_c3_house_static": StrategyConfig(name="k1_c3_house_static", signal_family="k1_c3_house_static", sigma_target=0.12, g_max=1.0, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=1.0), description="1x Phase 12 static C3 + SL=10*ATR + deadband CPPI + net_cap (0 ML)."),
    "k1_c3_house_static_2x": StrategyConfig(name="k1_c3_house_static_2x", signal_family="k1_c3_house_static", sigma_target=0.24, g_max=2.0, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=1.5), description="2x Phase 12 static C3 + SL=10*ATR + deadband CPPI + net_cap (0 ML)."),
    "k1_c3_house_static_5x": StrategyConfig(name="k1_c3_house_static_5x", signal_family="k1_c3_house_static", sigma_target=0.60, g_max=5.0, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=2.2), description="5x Phase 12 static C3 + SL=10*ATR + deadband CPPI + net_cap (0 ML)."),
    "k1_c3_house_static_7x": StrategyConfig(name="k1_c3_house_static_7x", signal_family="k1_c3_house_static", sigma_target=0.84, g_max=7.0, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=2.2), description="7x Phase 12 static C3 + SL=10*ATR + deadband CPPI + net_cap (0 ML)."),
    "k2_c3_intervals_ppo": StrategyConfig(name="k2_c3_intervals_ppo", signal_family="k2_c3_intervals_ppo", sigma_target=0.12, g_max=1.0, checkpoint_path=DEFAULT_PHASE12_SIGNALS, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=1.0), description="1x Phase 12 C3 + RL post-trained intervals (rm, bm, sl)."),
    "k2_c3_intervals_ppo_2x": StrategyConfig(name="k2_c3_intervals_ppo_2x", signal_family="k2_c3_intervals_ppo", sigma_target=0.24, g_max=2.0, checkpoint_path=DEFAULT_PHASE12_SIGNALS, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=1.5), description="2x Phase 12 C3 + RL post-trained intervals (rm, bm, sl)."),
    "k2_c3_intervals_ppo_5x": StrategyConfig(name="k2_c3_intervals_ppo_5x", signal_family="k2_c3_intervals_ppo", sigma_target=0.60, g_max=5.0, checkpoint_path=DEFAULT_PHASE12_SIGNALS, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=2.2), description="5x Phase 12 C3 + RL post-trained intervals (rm, bm, sl)."),
    "k2_c3_intervals_ppo_7x": StrategyConfig(name="k2_c3_intervals_ppo_7x", signal_family="k2_c3_intervals_ppo", sigma_target=0.84, g_max=7.0, checkpoint_path=DEFAULT_PHASE12_SIGNALS, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=2.2), description="7x Phase 12 C3 + RL post-trained intervals (rm, bm, sl)."),
    "k3_c3_full_ppo": StrategyConfig(name="k3_c3_full_ppo", signal_family="k3_c3_full_ppo", sigma_target=0.12, g_max=1.0, checkpoint_path=DEFAULT_PHASE12_SIGNALS, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=1.0), description="1x Phase 12 full C3 + H4_house_ppo hybrid w/ CPPI."),
    "k3_c3_full_ppo_2x": StrategyConfig(name="k3_c3_full_ppo_2x", signal_family="k3_c3_full_ppo", sigma_target=0.24, g_max=2.0, checkpoint_path=DEFAULT_PHASE12_SIGNALS, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=1.5), description="2x Phase 12 full C3 + H4_house_ppo hybrid w/ CPPI."),
    "k3_c3_full_ppo_5x": StrategyConfig(name="k3_c3_full_ppo_5x", signal_family="k3_c3_full_ppo", sigma_target=0.60, g_max=5.0, checkpoint_path=DEFAULT_PHASE12_SIGNALS, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=2.2), description="5x Phase 12 full C3 + H4_house_ppo hybrid w/ CPPI."),
    "k3_c3_full_ppo_7x": StrategyConfig(name="k3_c3_full_ppo_7x", signal_family="k3_c3_full_ppo", sigma_target=0.84, g_max=7.0, checkpoint_path=DEFAULT_PHASE12_SIGNALS, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=2.2), description="7x Phase 12 full C3 + H4_house_ppo hybrid w/ CPPI."),
    "k4_c3_full_ppo_nocppi": StrategyConfig(name="k4_c3_full_ppo_nocppi", signal_family="k4_c3_full_ppo_nocppi", sigma_target=0.12, g_max=1.0, checkpoint_path=DEFAULT_PHASE12_SIGNALS, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.0, cppi_dd_limit=0.99, cppi_floor=1.0, net_cap=1.0), description="1x Phase 12 full C3 + H4_house_ppo hybrid without external CPPI."),
    "k4_c3_full_ppo_nocppi_2x": StrategyConfig(name="k4_c3_full_ppo_nocppi_2x", signal_family="k4_c3_full_ppo_nocppi", sigma_target=0.24, g_max=2.0, checkpoint_path=DEFAULT_PHASE12_SIGNALS, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.0, cppi_dd_limit=0.99, cppi_floor=1.0, net_cap=1.5), description="2x Phase 12 full C3 + H4_house_ppo hybrid without external CPPI."),
    "k4_c3_full_ppo_nocppi_5x": StrategyConfig(name="k4_c3_full_ppo_nocppi_5x", signal_family="k4_c3_full_ppo_nocppi", sigma_target=0.60, g_max=5.0, checkpoint_path=DEFAULT_PHASE12_SIGNALS, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.0, cppi_dd_limit=0.99, cppi_floor=1.0, net_cap=2.2), description="5x Phase 12 full C3 + H4_house_ppo hybrid without external CPPI."),
    "k4_c3_full_ppo_nocppi_7x": StrategyConfig(name="k4_c3_full_ppo_nocppi_7x", signal_family="k4_c3_full_ppo_nocppi", sigma_target=0.84, g_max=7.0, checkpoint_path=DEFAULT_PHASE12_SIGNALS, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.0, cppi_dd_limit=0.99, cppi_floor=1.0, net_cap=2.2), description="7x Phase 12 full C3 + H4_house_ppo hybrid without external CPPI."),
    "meta13_logreg": StrategyConfig(name="meta13_logreg", signal_family="meta13_logreg", sigma_target=0.12, g_max=1.0, checkpoint_path=DEFAULT_PHASE13_GATE_LOGREG, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=1.0), description="1x Phase 13 K1 gated by logistic meta-model (episode win-prob abstention)."),
    "meta13_logreg_2x": StrategyConfig(name="meta13_logreg_2x", signal_family="meta13_logreg", sigma_target=0.24, g_max=2.0, checkpoint_path=DEFAULT_PHASE13_GATE_LOGREG, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=1.5), description="2x Phase 13 K1 gated by logistic meta-model."),
    "meta13_hgb": StrategyConfig(name="meta13_hgb", signal_family="meta13_hgb", sigma_target=0.12, g_max=1.0, checkpoint_path=DEFAULT_PHASE13_GATE_HGB, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=1.0), description="1x Phase 13 K1 gated by HistGBM meta-model (episode win-prob abstention)."),
    "meta13_hgb_2x": StrategyConfig(name="meta13_hgb_2x", signal_family="meta13_hgb", sigma_target=0.24, g_max=2.0, checkpoint_path=DEFAULT_PHASE13_GATE_HGB, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=1.5), description="2x Phase 13 K1 gated by HistGBM meta-model."),
    "looped10m_sft": StrategyConfig(name="looped10m_sft", signal_family="looped10m_sft", sigma_target=0.12, g_max=1.0, checkpoint_path=DEFAULT_PHASE14_SIGNALS, description="1x Phase 14 ~9.4M-param looped cross-asset Transformer SFT (Modal L40S)."),
    "looped10m_sft_2x": StrategyConfig(name="looped10m_sft_2x", signal_family="looped10m_sft", sigma_target=0.24, g_max=2.0, checkpoint_path=DEFAULT_PHASE14_SIGNALS, description="2x Phase 14 ~9.4M-param looped cross-asset Transformer SFT."),
    "looped10m_rl": StrategyConfig(name="looped10m_rl", signal_family="looped10m_rl", sigma_target=0.12, g_max=1.0, checkpoint_path=DEFAULT_PHASE14_SIGNALS, description="1x Phase 14 ~9.4M-param looped Transformer PPO post-trained (pretrain gate dependent)."),
    "looped10m_rl_2x": StrategyConfig(name="looped10m_rl_2x", signal_family="looped10m_rl", sigma_target=0.24, g_max=2.0, checkpoint_path=DEFAULT_PHASE14_SIGNALS, description="2x Phase 14 ~9.4M-param looped Transformer PPO post-trained."),
    "k1v2_band_slice_2x": StrategyConfig(name="k1v2_band_slice_2x", signal_family="k1_c3_house_static", sigma_target=0.24, g_max=2.0, kappa_b=12.0, exec_slice_frac=0.5, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.0, cppi_dd_limit=0.99, cppi_floor=1.0, net_cap=1.5), description="2x Phase 15 Step3 chosen: K1 signal, CPPI off, kappa_b=12 wide band, 50% sliced non-forced rebalances."),
    "k1v2_adaptive_carry_2x": StrategyConfig(name="k1v2_adaptive_carry_2x", signal_family="k1v2_adaptive_carry", sigma_target=0.24, g_max=2.0, kappa_b=12.0, exec_slice_frac=0.5, stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, cppi_dd_start=0.0, cppi_dd_limit=0.99, cppi_floor=1.0, net_cap=1.5), description="2x Phase 15 Step4 chosen: funding-adaptive carry weight (thr p75=0.000957/day, boost 0.75) on Step3 V2 execution."),
}


def get_strategy_preset(name: str) -> StrategyConfig:
    """Return an immutable strategy preset by name."""
    key = name.strip().lower()
    if key not in _PRESETS:
        valid = ", ".join(sorted(_PRESETS))
        raise KeyError(f"Unknown strategy preset {name!r}. Valid presets: {valid}")
    return _PRESETS[key]


def list_strategy_presets() -> list[str]:
    """Return sorted names of all built-in strategy presets."""
    return sorted(_PRESETS)
