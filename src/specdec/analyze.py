from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .data import DOMAINS
from .utils import ensure_dir, read_jsonl, write_json


plt.rcParams.update(
    {
        "font.size": 11.5,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10,
    }
)


PURPLE = "#7030A0"
ORANGE = "#E67A0F"
TEAL = "#1F8A8A"
GOLD = "#C9A227"
INK = "#222222"

SHORT = {
    "Qwen/Qwen2.5-1.5B-Instruct": "general",
    "Qwen/Qwen2.5-Coder-1.5B-Instruct": "code",
    "Qwen/Qwen2.5-Math-1.5B-Instruct": "math",
}


def _short(name: str) -> str:
    if name in SHORT:
        return SHORT[name]
    low = name.lower()
    if "coder" in low or "code" in low:
        return "code"
    if "math" in low:
        return "math"
    if "general" in low or "instruct" in low:
        return "general"
    return name.split("/")[-1]


def _load_raw(raw_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(raw_dir.glob("*.jsonl")):
        rows.extend(read_jsonl(path))
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame["target_short"] = frame["target"].map(_short)
    return frame


def _aggregate(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        frame.groupby(["target", "target_short", "domain", "config"], dropna=False)
        .agg(
            n_runs=("acceptance", "size"),
            acceptance_mean=("acceptance", "mean"),
            acceptance_std=("acceptance", "std"),
            tokens_per_s_median=("tokens_per_s", "median"),
            tokens_per_s_p95=("tokens_per_s", lambda values: float(np.percentile(values, 95))),
            exact_match_mean=("exact_match", "mean"),
            peak_mem_gb_max=("peak_mem_gb", "max"),
            n_new_tokens_mean=("n_new_tokens", "mean"),
            k=("k", "first"),
        )
        .reset_index()
    )
    baseline = (
        grouped[grouped["config"] == "target_generate"]
        .groupby("target", as_index=False)["tokens_per_s_median"]
        .median()
        .rename(columns={"tokens_per_s_median": "baseline_tokens_per_s"})
    )
    grouped = grouped.merge(baseline, on="target", how="left")
    grouped["speedup"] = grouped["tokens_per_s_median"] / grouped["baseline_tokens_per_s"]
    return grouped


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(number):
        return None
    return number


def _nested_acceptance(summary: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    nested: dict[str, dict[str, dict[str, float]]] = {}
    for row in summary.itertuples():
        if not str(row.config).startswith("spec_"):
            continue
        nested.setdefault(row.target_short, {}).setdefault(row.domain, {})[row.config] = (
            _safe_float(row.acceptance_mean) or 0.0
        )
    return nested


def _nested_speedup(summary: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Average speedup over the four domains, so one domain cannot overwrite another."""
    nested: dict[str, dict[str, float]] = {}
    frame = summary.dropna(subset=["speedup"])
    for (target, config), rows in frame.groupby(["target_short", "config"]):
        nested.setdefault(str(target), {})[str(config)] = float(rows["speedup"].mean())
    return nested


def _plot_heatmap(summary: pd.DataFrame, path: Path) -> bool:
    frame = summary[summary["config"] == "spec_k4"]
    if frame.empty:
        return False
    pivot = frame.pivot(index="target_short", columns="domain", values="acceptance_mean")
    pivot = pivot.reindex(index=["general", "code", "math"], columns=list(DOMAINS))
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)
    image = ax.imshow(pivot.values, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), [name.title() for name in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), [name.title() for name in pivot.index])
    for row in range(pivot.shape[0]):
        for col in range(pivot.shape[1]):
            value = pivot.values[row, col]
            if np.isnan(value):
                continue
            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.6 else INK,
                fontsize=11,
                fontweight="bold",
            )
    ax.set_title("Draft acceptance by target and domain (K = 4)", fontsize=13, color=INK)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    colorbar.set_label("acceptance", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def _plot_speedup(summary: pd.DataFrame, path: Path) -> bool:
    fixed = summary[summary["config"].str.match(r"spec_k\d+$", na=False)].copy()
    if fixed.empty:
        return False
    fixed["k"] = fixed["config"].str.extract(r"(\d+)").astype(int)
    gates = summary[summary["config"].str.match(r"spec_(conf|cal)_", na=False)].copy()
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)
    colors = {"general": PURPLE, "code": TEAL, "math": ORANGE}
    ks = sorted(fixed["k"].unique())
    positions = {k: i for i, k in enumerate(ks)}
    gate_x = len(ks)
    for target in ["general", "code", "math"]:
        rows = (
            fixed[fixed["target_short"] == target]
            .groupby("k", as_index=False)["speedup"]
            .mean()
            .sort_values("k")
        )
        if rows.empty:
            continue
        ax.plot(
            [positions[int(k)] for k in rows["k"]],
            rows["speedup"],
            marker="o",
            linewidth=2.2,
            color=colors[target],
            label=target.title(),
        )
        gate_rows = gates[gates["target_short"] == target]
        if not gate_rows.empty:
            best = gate_rows.sort_values("speedup", ascending=False).iloc[0]
            ax.scatter(
                [gate_x],
                [float(best["speedup"])],
                marker="*",
                s=220,
                color=colors[target],
                edgecolors="white",
                linewidths=0.8,
                zorder=5,
            )
    ax.axhline(1.0, color="#999999", linestyle="--", linewidth=1, label="target-only")
    ax.set_xlabel("fixed draft length K, then confidence gate")
    ax.set_ylabel("speedup vs. target-only")
    ax.set_title(
        "Fixed K vs. confidence gate (mean of 4 domains)", fontsize=13, color=INK
    )
    ax.set_xticks([positions[k] for k in ks] + [gate_x])
    ax.set_xticklabels([f"K={k}" for k in ks] + ["gate"])
    ax.axvline(gate_x - 0.5, color="#DDDDDD", linewidth=1)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="#555555",
            markeredgecolor="white",
            markersize=12,
            label="confidence gate",
        )
    )
    ax.legend(handles=handles, frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def _plot_acceptance_vs_speedup(summary: pd.DataFrame, path: Path) -> bool:
    frame = summary[summary["config"].str.startswith("spec_", na=False)].copy()
    if frame.empty:
        return False
    agg = (
        frame.groupby(["target_short", "config"])
        .agg(acceptance=("acceptance_mean", "mean"), speedup=("speedup", "mean"))
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)
    colors = {"general": PURPLE, "code": TEAL, "math": ORANGE}
    for target in ["general", "code", "math"]:
        rows = agg[agg["target_short"] == target]
        if rows.empty:
            continue
        fixed = rows[rows["config"].str.match(r"spec_k\d+$", na=False)]
        gates = rows[rows["config"].str.match(r"spec_(conf|cal)_", na=False)]
        ax.scatter(
            fixed["acceptance"],
            fixed["speedup"],
            s=55,
            color=colors[target],
            alpha=0.85,
            edgecolors="white",
            linewidths=0.5,
        )
        ax.scatter(
            gates["acceptance"],
            gates["speedup"],
            s=140,
            marker="*",
            color=colors[target],
            edgecolors="white",
            linewidths=0.7,
        )
    ax.axhline(1.0, color="#999999", linestyle="--", linewidth=1)
    ax.set_xlabel("mean acceptance")
    ax.set_ylabel("speedup vs. target-only")
    ax.set_title("Acceptance is not wall-clock speedup", fontsize=13, color=INK)
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=colors[target],
            markersize=8,
            label=target.title(),
        )
        for target in ["general", "code", "math"]
    ]
    handles += [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#777777",
            markersize=7,
            label="fixed K",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="#777777",
            markersize=12,
            label="confidence gate",
        ),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=2, loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def _plot_distill(summary: pd.DataFrame, path: Path) -> bool:
    frame = summary[summary["config"].str.match(r"distill_\d+_k4$", na=False)].copy()
    if frame.empty:
        return False
    frame["budget"] = frame["config"].str.extract(r"(\d+)").astype(int)
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)
    colors = {"general": PURPLE, "code": TEAL, "math": ORANGE}
    plotted = 0
    for target in ["general", "code", "math"]:
        rows = frame[frame["target_short"] == target].sort_values("budget")
        if rows.empty:
            continue
        base = summary[
            (summary["target_short"] == target) & (summary["config"] == "spec_k4")
        ]
        xs = [0] + (rows["budget"] / 1000).tolist()
        ys = ([float(base["acceptance_mean"].iloc[0])] if not base.empty else [np.nan]) + (
            rows["acceptance_mean"].tolist()
        )
        ax.plot(xs, ys, marker="o", linewidth=2.2, color=colors[target], label=target.title())
        plotted += 1
    ax.set_xlabel("target-generated tokens used for distillation (k)")
    ax.set_ylabel("acceptance at K = 4")
    ax.set_title("How many target tokens buy back acceptance?", fontsize=13, color=INK)
    if plotted:
        ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def analyze(cfg: dict[str, Any]) -> dict[str, Any]:
    results_dir = Path(cfg["output"]["dir"])
    raw_dir = Path(cfg["output"]["raw_dir"])
    figures_dir = ensure_dir(cfg["output"]["figures_dir"])
    frame = _load_raw(raw_dir)
    if frame.empty:
        summary: dict[str, Any] = {
            "meta": {
                "status": "pending",
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "n_runs": 0,
            },
            "note": "No raw results yet. Run the evaluation and distillation stages first.",
        }
        write_json(results_dir / "summary.json", summary)
        (results_dir / "poster_numbers.md").write_text(
            "# Poster numbers\n\nPending: no raw results yet.\n", encoding="utf-8"
        )
        return summary

    summary_frame = _aggregate(frame)
    summary_frame.to_csv(results_dir / "summary.csv", index=False)
    figures: dict[str, str] = {}
    if _plot_heatmap(summary_frame, figures_dir / "fig_acceptance_heatmap.png"):
        figures["acceptance_heatmap"] = "results/figures/fig_acceptance_heatmap.png"
    if _plot_speedup(summary_frame, figures_dir / "fig_speedup_vs_k.png"):
        figures["speedup_vs_k"] = "results/figures/fig_speedup_vs_k.png"
    if _plot_acceptance_vs_speedup(
        summary_frame, figures_dir / "fig_acceptance_vs_speedup.png"
    ):
        figures["acceptance_vs_speedup"] = "results/figures/fig_acceptance_vs_speedup.png"
    if _plot_distill(summary_frame, figures_dir / "fig_distill_curve.png"):
        figures["distill_curve"] = "results/figures/fig_distill_curve.png"

    spec_rows = frame[frame["kind"] == "spec"]
    exact = spec_rows["exact_match"].dropna()
    exact_rate = float(exact.mean()) if len(exact) else None
    acceptance = _nested_acceptance(summary_frame)
    speedup = _nested_speedup(summary_frame)
    baseline_tps = {
        str(row.target_short): _safe_float(row.tokens_per_s_median)
        for row in summary_frame[summary_frame["config"] == "target_generate"].itertuples()
    }

    best: dict[str, Any] = {}
    spec_frame = summary_frame[summary_frame["config"].str.startswith("spec_")]
    if not spec_frame.empty:
        averaged = (
            spec_frame.groupby(["target_short", "config"], as_index=False)
            .agg(speedup=("speedup", "mean"), acceptance=("acceptance_mean", "mean"))
            .dropna(subset=["speedup"])
        )
        for target in ["general", "code", "math"]:
            rows = averaged[averaged["target_short"] == target]
            if rows.empty:
                continue
            row = rows.sort_values("speedup", ascending=False).iloc[0]
            best[target] = {
                "config": row["config"],
                "speedup": _safe_float(row["speedup"]),
                "acceptance": _safe_float(row["acceptance"]),
            }

    distill: dict[str, dict[str, Any]] = {}
    distill_rows = summary_frame[summary_frame["config"].str.match(r"distill_\d+_k4$", na=False)]
    for row in distill_rows.itertuples():
        budget = int(row.config.split("_")[1])
        distill.setdefault(row.target_short, {})[str(budget)] = {
            "acceptance": _safe_float(row.acceptance_mean),
            "speedup": _safe_float(row.speedup),
        }

    payload = {
        "meta": {
            "status": "final",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "n_runs": int(len(frame)),
            "n_prompts": int(frame["prompt_id"].nunique()),
            "targets": sorted(frame["target"].unique().tolist()),
            "domains": sorted(frame["domain"].unique().tolist()),
            "max_new_tokens": int(frame["max_new_tokens"].max()),
        },
        "overall": {
            "exact_match_rate": exact_rate,
            "n_spec_runs": int(len(spec_rows)),
        },
        "acceptance": acceptance,
        "speedup": speedup,
        "baseline_tokens_per_s": baseline_tps,
        "best": best,
        "distill": distill,
        "figures": figures,
    }
    write_json(results_dir / "summary.json", payload)
    _write_poster_numbers(results_dir / "poster_numbers.md", payload)
    return payload


def _fmt(value: Any, digits: int = 2) -> str:
    number = _safe_float(value)
    return "—" if number is None else f"{number:.{digits}f}"


def _write_poster_numbers(path: Path, payload: dict[str, Any]) -> None:
    lines = ["# Poster numbers", ""]
    meta = payload["meta"]
    lines.append(f"- Runs: {meta['n_runs']} over {meta['n_prompts']} prompts")
    lines.append(f"- Exact greedy match: {_fmt(payload['overall']['exact_match_rate'], 3)}")
    lines.append("")
    lines.append("## Acceptance at K = 4")
    for target, by_domain in payload["acceptance"].items():
        values = [f"{domain} {_fmt(by_domain.get(domain, {}).get('spec_k4'))}" for domain in DOMAINS]
        lines.append(f"- **{target}**: " + ", ".join(values))
    lines.append("")
    lines.append("## Best speedup")
    for target, row in payload["best"].items():
        lines.append(
            f"- **{target}**: {row['config']} → {_fmt(row['speedup'])}× "
            f"(acceptance {_fmt(row['acceptance'])})"
        )
    if payload.get("distill"):
        lines.append("")
        lines.append("## Distillation")
        for target, budgets in payload["distill"].items():
            values = [
                f"{int(budget) // 1000}k: {_fmt(entry['acceptance'])}"
                for budget, entry in sorted(budgets.items(), key=lambda item: int(item[0]))
            ]
            lines.append(f"- **{target}**: " + ", ".join(values))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
