"""
Workspace figure redraw (R3 #5: readability). Plots measured tip positions
only: training cases in grey, the two held-out test cases in colour.
Top view (x-y) and side view (x-z), sized for one IEEE column (3.5 in).

Run from pipeline/:  python camera_ready/fig_workspace.py
Output: ../paper/figures/fig-workspace-v2.{pdf,png}
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,  # TrueType, not Type 3 (PaperCept compliance)
    "ps.fonttype": 42,
})

df = pd.read_csv("robot_data_new.csv")
tr = df[df["split"] == "train"]
te = df[df["split"] == "test"]
cases = sorted(te["case"].unique())
colors = ["#1f4e9c", "#c0392b"]
labels = ["Test: A+B(+) & C+D(−)", "Test: A+D(−) & B+C(+)"]

fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9),
                         gridspec_kw={"width_ratios": [1.15, 1]})
for ax, (h, v, hl, vl) in zip(axes, [("x", "y", "$x$ (mm)", "$y$ (mm)"),
                                      ("x", "z", "$x$ (mm)", "$z$ (mm)")]):
    ax.scatter(tr[h], tr[v], s=1.5, c="#b0b0b0", lw=0, label="Training cases",
               rasterized=True)
    for c, col, lab in zip(cases, colors, labels):
        d = te[te["case"] == c]
        ax.scatter(d[h], d[v], s=2.0, c=col, lw=0, label=lab, rasterized=True)
    ax.set_xlabel(hl)
    ax.set_ylabel(vl, labelpad=1)
    ax.grid(True, lw=0.3, color="#dddddd")
    ax.tick_params(length=2, pad=1.5)
axes[0].set_aspect("equal", adjustable="datalim")
axes[0].set_title("Top view", fontsize=8, pad=2)
axes[1].set_title("Side view", fontsize=8, pad=2)

h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False,
           markerscale=4, handletextpad=0.2, columnspacing=0.8,
           bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.1, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(f"../paper/figures/fig-workspace-v2.{ext}", dpi=300, bbox_inches="tight")
print("Saved ../paper/figures/fig-workspace-v2.{pdf,png}")
