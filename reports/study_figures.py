"""Generate the transfer and biomedical figures from the audit tables."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INK, BLUE, RUST = "#172c39", "#006991", "#b4491d"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
    "svg.hashsalt": "joint-studies", "text.color": INK, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#98a5af", "ytick.major.size": 0, "xtick.color": INK,
    "ytick.color": INK, "axes.titlepad": 14, "axes.titleweight": "bold",
})


def rows(name):
    with (ROOT / name).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    for ext in ("svg", "pdf"):
        fig.savefig(ROOT / "figures" / f"{name}.{ext}", bbox_inches="tight",
                    metadata={"Date" if ext == "svg" else "CreationDate": None})


def style(ax, title, xlabel):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dbe3e8", linewidth=.7)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, labelpad=8)


def transfer():
    data = rows("transfer/cells.csv")
    fig, ax = plt.subplots(figsize=(8, 2.7))
    style(ax, "Effect of recovery under the 14-call cap", "Change in exact accuracy (percentage points)")
    ax.axvline(0, color=INK, lw=1)
    ax.axhline(1.5, color="#ccd7dd", lw=.7)
    labels = []
    for i, x in enumerate(data):
        y = 3-i
        label = "FKGQA" if x["dataset"] == "fkgqa" else "Spider4FedSPARQL"
        labels.append(label + "   /   " + ("LLM-A" if x["planner"] == "LLMA" else "Qwen"))
        a, b = [100*float(x["delta_"+k]) for k in ("low", "high")]
        v = float(x["pp"])
        ax.hlines(y, a, b, color=BLUE, lw=1.6)
        ax.scatter(v, y, facecolor=BLUE if float(x["p_holm"]) < .05 else "white",
                   edgecolor=BLUE, linewidth=1.6, s=48, zorder=4)
        ax.text(1.03, y, f"{v:+.3f}", transform=ax.get_yaxis_transform(), va="center")
    ax.set(yticks=[3, 2, 1, 0], yticklabels=labels, xlim=(-5.5, 1), ylim=(-.55, 3.55))
    save(fig, "transfer")


def biomedical():
    acc = {(x["system"], x["metric"]): 100*float(x["exact"])
           for x in rows("qald4/accuracy.csv") if x["split"] == "all"}
    use = {x["system"]: x for x in rows("qald4/resources.csv")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 2.55), gridspec_kw={"wspace": .18})
    style(a, "A   Answer accuracy", "Exact matches (%)")
    style(b, "B   Planner and agent usage", "Model tokens per question (thousands)")
    names = ("Joint + recovery", "SPARQL-MCP", "Agentic-FedSPARQL")
    for ax in (a, b):
        ax.set(yticks=[2, 1, 0], yticklabels=names if ax == a else [], ylim=(-.55, 2.55))
    for i, system in enumerate(("Joint", "MCP", "Agentic")):
        y = 2-i
        group = "Repeat" if i == 0 else system
        for mode, dy, color, marker in (("strict", .15, BLUE, "o"), ("first", -.15, RUST, "s")):
            v = acc[group, mode]
            a.scatter(v, y+dy, marker=marker, color=color, s=35,
                      label=("Strict" if mode == "strict" else "First column") if not i else None)
            a.text(v+2, y+dy, f"{v:.0f}", va="center", color=color)
        tokens = int(use[system]["tokens"])/50000
        b.barh(y, tokens, height=.32, color=BLUE)
        b.text(tokens+3, y, f"{tokens:.1f}", va="center")
    a.set(xlim=(0, 56), xticks=range(0, 51, 10))
    b.set(xlim=(0, 142), xticks=range(0, 121, 30))
    a.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, -0.58),
             handletextpad=.3, borderaxespad=0)
    save(fig, "qald4")


if __name__ == "__main__":
    transfer()
    biomedical()
