"""Regenerate vector figures from the released aggregate CSVs."""

from pathlib import Path
import csv
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#9aa7ae",
        "axes.linewidth": 0.6,
        "axes.labelcolor": "#243440",
        "text.color": "#172c39",
        "xtick.color": "#344956",
        "ytick.color": "#344956",
        "xtick.major.size": 3,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "svg.hashsalt": "joint2025",
        "svg.fonttype": "path",
    }
)
colors = ["#146497", "#b24b1d"]
datasets = ["fkgqa", "spider"]
names = ["FKGQA", "Spider4FedSPARQL"]
planners = ["Qwen", "LLMA"]
labels = ["Qwen 4B · step 2025", "LLM-A · Prompt V2"]


def load(file):
    with (HERE / (file + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT / (name + ".svg"), bbox_inches="tight", metadata={"Date": None})
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def performance():
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.25), sharey=True)
    fig.subplots_adjust(wspace=0.12, bottom=0.24)
    rows = {
        (r["dataset"], r["planner"]): r
        for r in load("metrics")
        if r["split"] == "all" and r["arm"] == "Joint"
    }
    for j, (d, ax) in enumerate(zip(datasets, axes)):
        for i, p in enumerate(planners):
            v = [float(rows[d, p][k]) for k in ["top1", "top2", "top3", "macro_f1"]]
            bars = ax.bar(
                [n + (0.19 if i else -0.19) for n in range(4)], v, width=0.35, color=colors[i]
            )
            ax.bar_label(bars, fmt="%.2f", fontsize=7.4, padding=2)
        ax.set_title(
            names[j] + "   (n = " + ("800" if not j else "1,420") + ")",
            loc="left",
            weight="bold",
            fontsize=10,
        )
        ax.set_xticks(range(4), ["Exact@1", "Exact@2", "Exact@3", "Macro F1@1"], fontsize=8)
        ax.set_ylim(0, 67)
        ax.grid(axis="y", color="#dde4e8", lw=0.55)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Score (%)")
    fig.legend([Patch(color=c) for c in colors], labels, loc="lower center", frameon=False, ncol=2)
    save(fig, "performance")


def ablations():
    rows = {(r["dataset"], r["planner"], r["arm"]): r for r in load("paired")}
    names_short = [
        "Source module",
        "Field upgrade",
        "Shortlist injection",
        "Source placement",
        "Endpoint quality",
        "Second pass",
        "Class and variable fit",
        "Field pruning",
        "Entity compatibility",
        "Direction bonus",
        "Repeated-slot check",
        "Observed target support",
        "Multi-hop routes",
        "Beam search (greedy)",
        "Soft placement score",
        "Numeric preference",
        "Filter evidence",
        "Anchor scores",
        "Predicate catalog fit",
        "Arc pruning",
        "Cross-endpoint links",
    ]
    keys = [
        "A1",
        "A2",
        "A3",
        "A4",
        "A5",
        "A6",
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        "C6",
        "C7",
        "C9",
        "C10",
        "C_numeric",
        "C_condition",
        "C_no_anchor_score",
        "C_no_predicate_fit",
        "C_arc",
        "C_cross_ref",
    ]
    arms = [next(a for _, _, a in rows if a == k or a.startswith(k + "_")) for k in keys]
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 8.8), sharey="row", gridspec_kw={"height_ratios": [20, 1.65]}
    )
    fig.subplots_adjust(left=0.245, right=0.98, wspace=0.09, hspace=0.19, bottom=0.115, top=0.95)
    for j, d in enumerate(datasets):
        for section, inds in enumerate([range(20), [20]]):
            ax = axes[section, j]
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#d9e0e3", lw=0.5)
            ax.axvline(0, color="#485961", lw=0.9)
            if not section:
                ax.set_title(names[j], loc="left", weight="bold", fontsize=11)
                ax.set_xlim(-3, 12)
                ax.xaxis.set_major_locator(FixedLocator([-2, 0, 2, 4, 6, 8, 10, 12]))
                ax.axhline(5.5, color="#87969e", lw=0.7)
            else:
                ax.set_xlim(-1, 46)
                ax.set_xticks([0, 10, 20, 30, 40])
            for y, n in enumerate(inds):
                if not y % 2:
                    ax.axhspan(y - 0.5, y + 0.5, color="#f1f5f7", zorder=-2)
                for i, p in enumerate(planners):
                    r = rows[d, p, arms[n]]
                    x, lo, hi = [float(r[k]) for k in ["drop_pp", "ci_low", "ci_high"]]
                    assert ax.get_xlim()[0] <= lo <= hi <= ax.get_xlim()[1], (lo, hi)
                    ax.errorbar(
                        x,
                        y + (0.15 if i else -0.15),
                        xerr=[[x - lo], [hi - x]],
                        fmt="os"[i],
                        markersize=4.2,
                        lw=1,
                        color=colors[i],
                        capsize=1.6,
                        markerfacecolor=colors[i] if float(r["holm_p"]) < 0.05 else "white",
                    )
            ax.set_yticks(range(len(inds)), [names_short[k] for k in inds], fontsize=8.7)
            ax.set_ylim(len(inds) - 0.45, -0.55)
    fig.text(0.61, 0.055, "Top-1 drop after removal (percentage points)", ha="center", fontsize=10)
    handles = [
        Line2D([], [], marker="os"[i], color=c, lw=1, label=labels[i]) for i, c in enumerate(colors)
    ]
    handles.append(
        Line2D(
            [],
            [],
            marker="o",
            color="#475663",
            lw=0,
            mfc="white",
            label="Open marker: adjusted p ≥ 0.05",
        )
    )
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    save(fig, "ablations")


def latency():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3), sharex=True, sharey=True)
    fig.subplots_adjust(bottom=0.26, wspace=0.14)
    series = [r for r in load("timing_ms") if r["arm"] == "Joint"]
    stages = ["T2", "T3", "T4", "T5", "T6", "seconds"]
    for j, (d, ax) in enumerate(zip(datasets, axes)):
        ax.set_title(names[j], loc="left", weight="bold", fontsize=10)
        ax.set_xscale("log")
        ax.grid(axis="x", which="major", color="#d9e0e3", lw=0.6)
        ax.set_axisbelow(True)
        for n, stage in enumerate(stages):
            for i, p in enumerate(planners):
                r = next(
                    r for r in series if (r["planner"], r["dataset"], r["stage"]) == (p, d, stage)
                )
                x, y = [float(r[k]) for k in ["median_ms", "p95_ms"]]
                h = n + (0.15 if i else -0.15)
                ax.plot([x, y], [h, h], color=colors[i], lw=1.35)
                ax.plot(x, h, "os"[i], ms=4, color=colors[i])
                ax.plot(y, h, "|", ms=7, color=colors[i])
        ax.set_yticks(
            range(6), ["Retrieval", "Grounding", "Compilation", "Execution", "Ranking", "Total"]
        )
        ax.set_ylim(5.55, -0.5)
        ax.axhline(4.5, lw=0.6, color="#9daeb7")
        ax.set_xlabel("Milliseconds (log scale)")
    fig.legend(
        [Line2D([], [], color=c, marker="os"[i]) for i, c in enumerate(colors)],
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
    )
    save(fig, "latency")


if __name__ == "__main__":
    performance()
    ablations()
    latency()
