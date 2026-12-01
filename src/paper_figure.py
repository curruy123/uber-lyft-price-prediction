# Figure 1 of the paper: drop-one-group ablation, validation and test, Uber and Lyft.
# Usage, from the repository root, after src/final_analysis.py:  python src/paper_figure.py
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42})
INK, MUTED, GRID, BLUE, BAND = "#191919", "#666666", "#e6e6e6", "#257de0", "#efefef"
src = os.environ.get("OUT_DIR", "outputs/final")
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(src, "fig_ablation_paper.pdf")
periods = [("validation", pd.read_csv(f"{src}/val_ablation_per_platform.csv")),
           ("test", pd.read_csv(f"{src}/test_ablation_per_platform.csv"))]
order = ["ride type", "distance", "route", "time", "weather"]
alld = np.concatenate([[float(x) for x in s.split(",")] for _, a in periods for s in a.single_day_deltas])
lo = min(min(a.ci_low.min() for _, a in periods), alld.min()); hi = max(max(a.ci_high.max() for _, a in periods), alld.max())
x_lo, x_hi = lo * 1.5, hi * 1.5
fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.9), sharex=True, sharey=True)
for r, (plabel, abl) in enumerate(periods):
    for c, plat in enumerate(["Uber", "Lyft"]):
        ax = axes[r, c]
        pts = abl[abl.platform == plat].set_index("group").loc[order]
        y = np.arange(len(order))
        ax.axvspan(-0.01, 0.01, color=BAND, zorder=0, lw=0)
        ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
        for yi, g in zip(y, order):
            d = np.array([float(v) for v in pts.loc[g, "single_day_deltas"].split(",")])
            ax.scatter(d, np.full(len(d), yi + 0.25), s=9, facecolor="white", edgecolor=MUTED, lw=0.8, zorder=2)
        ax.hlines(y, pts.ci_low, pts.ci_high, color=BLUE, lw=1.6, zorder=3)
        ax.scatter(pts.delta_rmse, y, s=26, color=BLUE, edgecolor="white", lw=1.2, zorder=4)
        ax.set_xscale("symlog", linthresh=0.01, linscale=0.6)
        ax.set_xlim(x_lo, x_hi)
        ticks = [t for t in [-1, -0.1, 0, 0.1, 1, 10] if x_lo <= t <= x_hi]
        ax.set_xticks(ticks, [("−" if t < 0 else "") + (f"${abs(t):g}" if abs(t) >= 1 else f"${abs(t):.2f}" if t else "0") for t in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_yticks(y, order)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.tick_params(axis="x", colors=MUTED, labelcolor=INK, labelsize=7)
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.set_title(f"{plat}, {plabel}", loc="left", fontsize=8, color=INK, fontweight="bold")
        if c == 0: ax.set_ylabel("Feature group removed", fontsize=7.5)
axes[0, 0].invert_yaxis()
handles = [Line2D([], [], marker="o", color=BLUE, markeredgecolor="white", markersize=5.5, lw=1.6, label="All dates in the period, 95% day-block interval"),
           Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=MUTED, markersize=4, label="Single date"),
           plt.Rectangle((0, 0), 1, 1, color=BAND, label="Under one cent")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
fig.supxlabel("Increase in RMSE when the group is removed (dollars; symmetric-log axis, linear within \u00b11 cent)", fontsize=7.5, y=0.065)
fig.tight_layout(rect=(0, 0.065, 1, 1), h_pad=0.9, w_pad=1.2)
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
