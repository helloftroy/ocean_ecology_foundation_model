"""Bar chart of the G-fair result (granite_fair summary.csv): mean over components of the pooled OOF R^2,
CatBoost, causal window, paired rows, per assay and CV scheme. No title (caption goes in the text).

    python scripts/plot_granite_fair.py ../eval_results/granite_fair/summary.csv ../eval_results/granite_fair/granite_fair_bars.png
    python scripts/plot_granite_fair.py ../eval_results/granite_fair/summary.csv ../eval_results/granite_fair/granite_fair_eventdate.png event_date
The optional third argument draws one scheme only (16S and 18S side by side; for showing people).
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
SETS = [("v3_A_s1/e1@causal", "Florida-only model", "#2a78d6"),
        ("j5_A_s1/e1@causal", "Short global pilot", "#1baf7a"),
        ("granite", "Granite", "#eb6834"),
        ("raw@causal", "Raw reflectance", "#8a8f98")]
SCHEMES = [("block12.6km", "12.6 km blocks"), ("cruise", "Cruise"), ("event_date", "Event date"),
           ("year2024", "2024 hold-out")]

d = pd.read_csv(sys.argv[1])
d = d[(d["rows"] == "paired") & (d["probe"] == "catboost")]
m = d.groupby(["assay", "set", "scheme"])["r2"].mean()
if len(sys.argv) > 3:
    sch = sys.argv[3]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    x = np.arange(2)
    w = 0.2
    for k, (key, lab, col) in enumerate(SETS):
        v = [m[(a, key, sch)] for a in ["16s", "18s"]]
        bars = ax.bar(x + (k - 1.5) * w, v, w * 0.9, color=col, label=lab, edgecolor="white", linewidth=0.8)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2, color="#333")
    ax.set_xticks(x, ["16S", "18S"])
    ax.set_ylabel("R² (5-fold CV)")
    ax.set_ylim(0, 0.75)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(sys.argv[2], dpi=200)
    print(m.xs(sch, level="scheme").round(3).to_string())
    sys.exit()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
w = 0.2
for ax, assay in zip(axes, ["16s", "18s"]):
    x = np.arange(len(SCHEMES))
    for k, (key, lab, col) in enumerate(SETS):
        v = [m[(assay, key, s)] for s, _ in SCHEMES]
        ax.bar(x + (k - 1.5) * w, v, w * 0.9, color=col, label=lab, edgecolor="white", linewidth=0.8)
    ax.axhline(0, color="#555", lw=0.8)
    ax.set_xticks(x, [n for _, n in SCHEMES])
    ax.set_xlabel(assay.upper(), labelpad=6, fontweight="bold")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Out-of-fold R² (mean over components)")
axes[0].legend(frameon=False, loc="lower left", fontsize=9)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=200)
print(m.unstack("scheme").round(3).to_string())
