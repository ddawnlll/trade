"""Generate the README progress charts under ``docs/assets/`` (PNG + SVG).

Every number below is copied from a committed evidence source:

* Phase titles / outcomes  -- ``research/phase*/phase*_report.md``
* Verification tallies     -- ``research/phase*/verification_report.md``
* Parity PnL (chart 3)     -- README "Verified Backtest Parity" table
* Nautilus deltas (chart 4)-- README "NautilusTrader 1.231.0 Cross-Check" table
* GPU step times (chart 5) -- README "GPU Support" section

Run (from the repository root, after ``pip install matplotlib``)::

    .venv\\Scripts\\python.exe docs\\make_readme_charts.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "assets"
OUT.mkdir(parents=True, exist_ok=True)

GREEN, AMBER, RED, GREY, TEAL, NAVY = "#2e8b57", "#e0a100", "#c0392b", "#95a5a6", "#1f77b4", "#34495e"


def save(fig, name: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {name}.png/.svg")


def style(ax, title, xlabel=None):
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.set_facecolor("white")


PHASES = ["0", "1", "2", "3", "4", "4b", "5", "6", "7", "8", "9", "10", "11", "12"]
PHASE_TITLES = [
    "Data census & seal attestation",
    "Synthetic pipeline proofs",
    "Real-data edge discovery (E6)",
    "Tabular ML M0-M4 - Gate 3A FAIL/STOP",
    "Portfolio P0-P5 + stress suite",
    "Leverage, asymmetric stops, MMR",
    "Final-test spec - STRICTLY SEALED",
    "New edges N1-N4 + Transformer T1-T4",
    "Daily MTF M5/M6 + S1 blend + stress",
    "Cross-asset GPU M8/M9 + Nautilus check",
    "Large RL Transformer M10 (SFT/PPO/GRPO)",
    "Orthogonal funding carry C1-C4",
    "House H1-H4 - no promotion (valid negative)",
    "C3+H4 hybrid K1-K4 - GOAL-9 MISS",
]

# ---------------------------------------------------------------- chart 1 ----
fig, ax = plt.subplots(figsize=(11, 6.2))
y = range(len(PHASES))[::-1]
for yi, ph, title in zip(y, PHASES, PHASE_TITLES):
    if ph == "5":
        ax.barh(yi, 1.0, color="#f2f3f4", edgecolor=RED, hatch="//", height=0.62)
        ax.text(0.99, yi, "SEALED - spec frozen, final slice never opened", va="center", ha="right",
                fontsize=9, color=RED, fontweight="bold")
    else:
        ax.barh(yi, 1.0, color=GREEN, height=0.62)
        ax.text(0.02, yi, title, va="center", ha="left", fontsize=9, color="white", fontweight="bold")
ax.set_yticks(list(y), [f"Phase {p}" for p in PHASES])
ax.set_xlim(0, 1)
ax.set_xticks([])
style(ax, "Research progress by phase - Phase 0 to Phase 12 (+ 4b)")
ax.text(0, -1.15, "Source: research/phase*/{*_report,verification_report}.md  |  Phase 5 has no results by design (sealed final slice).",
        fontsize=8, color=GREY)
save(fig, "phase_progress")

# ---------------------------------------------------------------- chart 2 ----
# PASS / WARN-or-INFO / FAIL tallies from research/phase*/verification_report.md
# (Phase 1: 62/62 pytest reproduction; Phase 2: 35/36 core + 1 strict provenance FAIL;
#  Phase 5: no verification run - sealed.)
TALLY = {
    "0": (26, 1, 0), "1": (62, 0, 0), "2": (35, 0, 1), "3": (32, 0, 0),
    "4": (26, 1, 0), "4b": (30, 1, 0), "5": (0, 0, 0), "6": (28, 1, 0),
    "7": (26, 2, 0), "8": (33, 2, 0), "9": (38, 2, 0), "10": (24, 4, 0),
    "11": (16, 5, 0), "12": (13, 0, 0),
}
fig, ax = plt.subplots(figsize=(11, 5.6))
x = range(len(PHASES))
passes = [TALLY[p][0] for p in PHASES]
warns = [TALLY[p][1] for p in PHASES]
fails = [TALLY[p][2] for p in PHASES]
ax.bar(x, passes, color=GREEN, label="PASS")
ax.bar(x, warns, bottom=passes, color=AMBER, label="WARN / INFO")
ax.bar(x, fails, bottom=[a + b for a, b in zip(passes, warns)], color=RED, label="FAIL")
for xi, p in enumerate(PHASES):
    total = sum(TALLY[p])
    ax.text(xi, total + 0.8, "sealed" if p == "5" else str(total), ha="center", fontsize=8.5,
            color=RED if p == "5" else NAVY, fontweight="bold")
ax.set_xticks(list(x), [f"P{p}" for p in PHASES])
ax.set_ylim(0, 72)
style(ax, "Independent verification checks per phase (PASS / WARN / FAIL)", "checks")
ax.legend(frameon=False, fontsize=9)
ax.text(0, -0.22, "Source: research/phase*/verification_report.md tallies. Phase 2 FAIL = strict post-run provenance drift (RT-P2-*); Phase 1 = 62/62 pytest reproduction.",
        fontsize=8, color=GREY, transform=ax.transAxes)
save(fig, "phase_verification")

# ---------------------------------------------------------------- chart 3 ----
parity = [("p1_e6 (1x)", 1971.55), ("l3_e6_5x (5x)", 11887.18), ("n4_btcspill (1x)", 2691.27),
          ("n4_btcspill_5x (5x)", 18800.28), ("t4_xf_res (1x)", 2174.57)]
fig, ax = plt.subplots(figsize=(10, 4.8))
bars = ax.barh([p[0] for p in parity], [p[1] for p in parity], color=TEAL)
for bar, (_, val) in zip(bars, parity):
    ax.text(val + 350, bar.get_y() + bar.get_height() / 2, f"+${val:,.2f}", va="center", fontsize=9.5, fontweight="bold")
ax.invert_yaxis()
ax.set_xlim(0, 22500)
style(ax, "Verified backtest parity - net PnL ($10,000, top30_pit, Selection, taker_1x)", "net PnL (USDT)")
ax.text(0, -0.20, "Source: README verified-parity table (targets from locked research benchmarks; max |diff| $0.18). Leverage differs per preset - see README.",
        fontsize=8, color=GREY, transform=ax.transAxes)
save(fig, "verified_parity_pnl")

# ---------------------------------------------------------------- chart 4 ----
nautilus = [("p1_e6 $10k", 0.008), ("p1_e6 $100", 0.010), ("n4_btcspill", 0.000),
            ("n4_btcspill_5x", 0.000), ("s1_e6_btc", 0.000), ("m9b_xasset", 0.006),
            ("m10b_1m_ppo", 0.005), ("m10b_1m_ppo_8x", 0.003), ("c4_carry", 0.007),
            ("c4_carry_8x", 0.011), ("h2_house", 0.006), ("h2_house_5x", 0.060)]
fig, ax = plt.subplots(figsize=(11, 4.8))
bars = ax.bar([p[0] for p in nautilus], [p[1] for p in nautilus], color=NAVY)
ax.axhline(0.1, color=RED, linestyle="--", linewidth=1.2)
ax.text(len(nautilus) - 0.4, 0.105, "0.10% reference", ha="right", fontsize=9, color=RED)
for bar, (_, val) in zip(bars, nautilus):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.003, f"{val:.3f}%", ha="center", fontsize=8)
ax.set_ylim(0, 0.13)
plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
style(ax, "NautilusTrader 1.231.0 cross-check - PnL difference vs custom engine (%)", "PnL delta (%)")
ax.text(0, -0.30, "Source: README NautilusTrader cross-check table (p_fill mode, Fees delta = $0.0000). All rows PASS; smallest |delta| bar = 0.000%.",
        fontsize=8, color=GREY, transform=ax.transAxes)
save(fig, "nautilus_delta")

# ---------------------------------------------------------------- chart 5 ----
fig, ax = plt.subplots(figsize=(8.5, 4.6))
bars = ax.bar(["CPU", "GPU (AMD RX 7800 XT, ROCm)\ncuda:0"], [5031.3, 46.0], color=[GREY, TEAL])
for bar, val in zip(bars, [5031.3, 46.0]):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 120, f"{val:,.1f} ms/step", ha="center",
            fontsize=10.5, fontweight="bold")
ax.annotate("109.29x speedup", xy=(1, 46), xytext=(0.45, 2600),
            fontsize=12, fontweight="bold", color=TEAL,
            arrowprops=dict(arrowstyle="->", color=TEAL))
ax.set_ylim(0, 5800)
style(ax, "Transformer step time: CPU vs GPU (B=16, N=30, L=64, d=64)", "ms per forward+backward step")
ax.text(0, -0.24, "Source: README GPU Support section (peak VRAM 830.5 MB). Large 1.01M-param model: 208.6x per-sample speedup.",
        fontsize=8, color=GREY, transform=ax.transAxes)
save(fig, "gpu_speedup")

print("done:", OUT)
