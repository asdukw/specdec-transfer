"""Plot the batch cost-scaling result: throughput rises, speedup does not."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
PURPLE = "#7030A0"
TEAL = "#1F8A8A"
ORANGE = "#E67A0F"
INK = "#222222"
GRAY = "#6E6E6E"


def main() -> int:
    data = json.loads((ROOT / "results" / "batch_scaling_summary.json").read_text(encoding="utf-8"))
    by_batch = data["by_batch"]
    batches = sorted((int(k) for k in by_batch), key=int)
    base = [by_batch[str(b)]["base_tokens_per_s"] for b in batches]
    spec = [by_batch[str(b)]["spec_tokens_per_s"] for b in batches]
    speedup = [by_batch[str(b)]["speedup"] for b in batches]

    fig, (ax_tps, ax_sp) = plt.subplots(
        1, 2, figsize=(7.6, 2.85), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    ax_tps.plot(batches, base, "o-", color=PURPLE, linewidth=1.9, markersize=4.2, label="target-only")
    ax_tps.plot(batches, spec, "s--", color=ORANGE, linewidth=1.9, markersize=4.2, label="speculative")
    ax_tps.set_xscale("log", base=2)
    ax_tps.set_yscale("log")
    ax_tps.set_xticks(batches)
    ax_tps.set_xticklabels([str(b) for b in batches], fontsize=8)
    ax_tps.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax_tps.tick_params(labelsize=8)
    ax_tps.set_xlabel("batch size (same prompt repeated)", fontsize=8.5, color=INK)
    ax_tps.set_ylabel("tokens / s (all rows)", fontsize=8.5, color=INK)
    ax_tps.set_title("Throughput scales 24x", fontsize=9.5, color=INK, fontweight="bold")
    ax_tps.grid(alpha=0.25, linewidth=0.6)
    ax_tps.legend(fontsize=7.5, frameon=False, loc="upper left")
    for spine in ("top", "right"):
        ax_tps.spines[spine].set_visible(False)

    ax_sp.plot(batches, speedup, "o-", color=TEAL, linewidth=1.9, markersize=4.2)
    ax_sp.axhline(1.0, color=GRAY, linestyle="--", linewidth=1.0)
    ax_sp.text(batches[-1], 1.02, "parity", fontsize=7, color=GRAY, ha="right")
    ax_sp.set_xscale("log", base=2)
    ax_sp.set_ylim(0.0, 1.25)
    ax_sp.set_xticks(batches)
    ax_sp.set_xticklabels([str(b) for b in batches], fontsize=8)
    ax_sp.tick_params(labelsize=8)
    ax_sp.set_xlabel("batch size", fontsize=8.5, color=INK)
    ax_sp.set_ylabel("speedup vs. target-only", fontsize=8.5, color=INK)
    ax_sp.set_title("Speedup stays ~0.55x", fontsize=9.5, color=INK, fontweight="bold")
    ax_sp.grid(alpha=0.25, linewidth=0.6)
    for spine in ("top", "right"):
        ax_sp.spines[spine].set_visible(False)

    fig.tight_layout()
    out = ROOT / "results" / "figures" / "fig_batch_scaling.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[batch] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
