"""Figures and LaTeX tables for the final report, from results/paper/results.json (python -m dancebuddy.evaluation
metrics --runs runs/final --out results/paper/results.json). Run: python results/paper/make_figures.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = json.loads((HERE / "results.json").read_text())
ORDER = ["pose_copy", "plain_copy", "agent", "agent_no_looks", "agent_no_moves", "agent_numbers"]
LABEL = {"pose_copy": "Pose copy", "plain_copy": "Plain copy", "agent": "Agent (full)",
         "agent_no_looks": "– no look", "agent_no_moves": "– no own moves", "agent_numbers": "– numbers only"}
SYSTEMS = [s for s in ORDER if any(r["system"] == s for r in ROWS)]
DANCES = sorted({r["dance"] for r in ROWS})
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "pdf.fonttype": 42})


def per_clip(system, key):
    """Each clip's mean over its repeats."""
    d = {}
    for r in ROWS:
        if r["system"] == system and r.get(key) is not None:
            d.setdefault(r["dance"], []).append(float(r[key]))
    return {k: float(np.mean(v)) for k, v in d.items()}


def mean_ci(vals):
    v = np.array(list(vals))
    if not len(v):
        return np.nan, 0.0
    return v.mean(), (1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)


def bars(ax, key, title, chance_key=None, ylim=(0, 1)):
    x = np.arange(len(SYSTEMS))
    m, c = zip(*[mean_ci(per_clip(s, key).values()) for s in SYSTEMS])
    ax.bar(x, m, width=0.6, color=BLUE, yerr=c, error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2},
           zorder=2)
    if chance_key:
        ch = [mean_ci(per_clip(s, chance_key).values())[0] for s in SYSTEMS]
        ax.scatter(x, ch, marker="_", s=120, color=INK2, zorder=3, label="chance")
        ax.legend(frameon=False, loc="upper left", fontsize=7)
    ax.set_xticks(x, [LABEL[s] for s in SYSTEMS], rotation=35, ha="right")
    ax.set_title(title, fontsize=8, color=INK)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)


fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
bars(axes[0], "px_accent_recall", "Accent recall (rendered pixels)")
bars(axes[1], "accent_recall", "Accent recall (motion)", chance_key="accent_chance")
bars(axes[2], "arm_follow", "Arm follow (correlation)", ylim=(-0.2, 1))
fig.tight_layout()
fig.savefig(HERE / "fig_systems.pdf")
fig.savefig(HERE / "fig_systems.png", dpi=200)

# per clip: plain copy vs full agent, pixel accent recall
if {"plain_copy", "agent"} <= set(SYSTEMS):
    a, b = per_clip("plain_copy", "px_accent_recall"), per_clip("agent", "px_accent_recall")
    clips = [d for d in DANCES if d in a and d in b]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    y = np.arange(len(clips))
    for i, d in enumerate(clips):
        ax.plot([a[d], b[d]], [i, i], color="#cccccc", lw=1.5, zorder=1)
    ax.scatter([a[d] for d in clips], y, s=28, color=BLUE, zorder=2, label="Plain copy",
               edgecolor="white", linewidth=1)
    ax.scatter([b[d] for d in clips], y, s=28, color=ORANGE, zorder=2, label="Agent (mean of runs)",
               edgecolor="white", linewidth=1)
    ax.set_yticks(y, clips)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Accent recall (rendered pixels)")
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
    fig.tight_layout()
    fig.savefig(HERE / "fig_per_clip.pdf")
    fig.savefig(HERE / "fig_per_clip.png", dpi=200)

# LaTeX table: mean ± 95% interval over clips
COLS = [("px_accent_recall", "Px acc."), ("px_beat_precision", "Px beat prec."), ("accent_recall", "Acc."),
        ("accent_chance", "Chance"), ("motion_corr", "Motion corr."), ("arm_follow", "Arm follow"),
        ("hands_in_frame", "Hands in"), ("passed", "Passed"), ("cost_usd", "Cost (\\$)")]
lines = ["\\begin{tabular}{l" + "c" * len(COLS) + "}", "\\toprule",
         "System & " + " & ".join(c for _, c in COLS) + " \\\\", "\\midrule"]
for s in SYSTEMS:
    cells = []
    for k, _ in COLS:
        m, c = mean_ci(per_clip(s, k).values())
        cells.append("--" if np.isnan(m) else (f"{m:.3f}" if k == "cost_usd" else f"{m:.2f}$\\pm${c:.2f}"))
    lines.append(LABEL[s].replace("–", "--") + " & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
(HERE / "table_systems.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
