"""IEEE-column-sized vector figures (PDF) for the IEEEtran version of the article."""
import os, pickle, __main__
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qusin_scenario import PLACES, place_xy
from sagin_v2 import V2, METHODS
__main__.V2 = V2
OUT = os.environ.get("IEEE_FIG_DIR", "../1_Report/Figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Nimbus Roman", "FreeSerif", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .4,
    "axes.linewidth": .6, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
v2 = pickle.load(open("results_qusin_v2/results.pkl", "rb")); raw = pickle.load(open("results_qusin_v2/paired_raw.pkl", "rb"))
v1 = pickle.load(open("results_qusin/results.pkl", "rb"))
COL = {"Q-Learning": "#d62728", "Random": "#9e9e9e", "MaxPower+Greedy": "#1f77b4", "BestUniform+Greedy": "#2ca02c",
       "GreedyLB": "#9467bd", "GreedyLB+LEO": "#8c564b", "GreedyLB+LEO(minP)": "#17becf", "SingleHAPS": "#ff7f0e"}
SH = ["Q-Learn", "Random", "MaxPow", "BestUni", "GreedyLB", "LB+LEO", "LB+LEO minP", "SingleHAPS"]
cent = place_xy()

def amap(ax, lay, key, nh, sub=None, title=""):
    col = plt.cm.Set1(np.arange(nh))
    for u, (x, y) in enumerate(lay["gu"]):
        h = lay[key][u]; ax.plot([x, lay["haps"][h][0]], [y, lay["haps"][h][1]], color=col[h], alpha=.3, lw=.5)
    ax.scatter(*lay["gu"].T, c=[col[h] for h in lay[key]], s=9, edgecolor="k", lw=.25, zorder=3)
    for h in range(nh):
        ax.scatter(*lay["haps"][h], marker="^" if sub is None or sub[h] == 0 else "s", s=55, color=col[h], edgecolor="k", lw=.6, zorder=4)
    for (n, *_), (cx, cy) in zip(PLACES, cent):
        ax.annotate(n, (cx, cy), xytext=(0, -9), textcoords="offset points", ha="center", fontsize=5.5, fontweight="bold", color="#333")
    ax.set_title(title + f"  users/HAPS: {np.bincount(lay[key], minlength=nh).tolist()}", fontsize=7)
    ax.set_xlabel("East (km)"); ax.set_aspect("equal")

# Fig A: first model red flag
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5), sharex=True, sharey=True)
amap(ax[0], v1["layout"], "g_assign", 4, None, "(a) Greedy"); amap(ax[1], v1["layout"], "q_assign", 4, None, "(b) Q-learning")
ax[0].set_ylabel("North (km)"); fig.tight_layout(); fig.savefig(f"{OUT}/fig_v1_collapse.pdf"); plt.close(fig)

# Fig D: v2 associations
L = v2["layout"]; fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.5), sharex=True, sharey=True)
for a, k, t in zip(ax, ["g_assign", "lb_assign", "q_assign"], ["(a) Greedy", "(b) GreedyLB", "(c) Q-learning"]):
    amap(a, L, k, 4, L["subband"], t)
ax[0].set_ylabel("North (km)"); fig.tight_layout(); fig.savefig(f"{OUT}/fig_assoc_v2.pdf"); plt.close(fig)

# Fig B: beam pattern
P = v2["p"]; fig, ax = plt.subplots(figsize=(3.4, 2.1)); off = np.linspace(0, 8, 400)
for g, c in [(20, "#888"), (27, "#1f77b4"), (35, "#d62728")]:
    t3 = np.sqrt(30000 / 10 ** (g / 10)); th = np.degrees(np.arctan(off / 20))
    ax.plot(off, -np.minimum(12 * (th / t3) ** 2, P.sla_db), color=c, lw=1.4, label=f"{g} dBi ($\\theta_{{3dB}}$={t3:.1f}$^\\circ$)")
ax.set_xlabel("Ground distance from beam centre (km), HAPS at 20 km"); ax.set_ylabel("Relative gain (dB)"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_beam.pdf"); plt.close(fig)

# Fig C: main comparison
spec = [("outage", "Outage (%)"), ("p5_rate", "5th-pct rate (Mbit/s)"), ("power_w", "Tx power (W)")]
fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.5))
for r, n in enumerate([30, 45]):
    for c, (k, yl) in enumerate(spec):
        ax = axes[r, c]
        for i, m in enumerate(METHODS):
            a = np.array(raw[n][m][k]); ax.bar(i, a.mean(), yerr=a.std() / np.sqrt(len(a)), color=COL[m], capsize=1.5, edgecolor="k", lw=.3, error_kw=dict(lw=.6))
        ax.set_xticks(range(8)); ax.set_xticklabels(SH if r == 1 else [""] * 8, rotation=45, ha="right", fontsize=6.5)
        ax.set_ylabel(yl); ax.set_title(f"{n} users", fontsize=7.5); ax.grid(axis="x", visible=False); ax.set_ylim(bottom=0)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_main.pdf"); plt.close(fig)

# Fig E: learning curve
cfg = v2["cfg"]; w = cfg.episodes // 200
sm = np.array([np.convolve(c, np.ones(w) / w, "valid") for c in v2["curves"]]); mu, sd = sm.mean(0), sm.std(0); x = np.arange(mu.size) + w
fig, ax = plt.subplots(figsize=(3.4, 2.1)); ax.plot(x, mu, color=COL["Q-Learning"], lw=1.2); ax.fill_between(x, mu - sd, mu + sd, color=COL["Q-Learning"], alpha=.2)
ax.axvline(cfg.eps_decay_frac * cfg.episodes, color="k", ls="--", lw=.7); ax.text(cfg.eps_decay_frac * cfg.episodes, ax.get_ylim()[0] + .3, " exploration ends", fontsize=6.5)
ax.set_xlabel("Training episode"); ax.set_ylabel("Training reward (sum-rate)"); fig.tight_layout(); fig.savefig(f"{OUT}/fig_learning.pdf"); plt.close(fig)

# Fig F: sweeps
S = v2["sweeps"]; names = [("n_users", "Number of users"), ("n_sub", "Frequency sub-bands"), ("beam_gain_dbi", "HAPS beam gain (dBi)")]
STY = {"Q-Learning": ("o", "-"), "GreedyLB": ("s", "--"), "GreedyLB+LEO": ("D", "-"), "GreedyLB+LEO(minP)": ("v", "-"), "BestUniform+Greedy": ("^", ":"), "SingleHAPS": ("x", "-")}
fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.7), sharex="col")
for j, (nm, xl) in enumerate(names):
    vals = list(S[nm].keys())
    for m in ["Q-Learning", "GreedyLB", "GreedyLB+LEO", "GreedyLB+LEO(minP)", "BestUniform+Greedy"] + (["SingleHAPS"] if nm == "n_users" else []):
        for r, k in enumerate(["outage", "power_w"]):
            a = [np.array(S[nm][v][m][k]) for v in vals]
            axes[r, j].errorbar(vals, [q.mean() for q in a], yerr=[q.std() / np.sqrt(len(q)) for q in a], marker=STY[m][0], ls=STY[m][1],
                                capsize=1.5, color=COL[m], lw=1, ms=3.5, label=m, elinewidth=.6)
    axes[1, j].set_xlabel(xl); axes[1, j].set_xticks(vals); axes[0, j].set_ylabel("Outage (%)"); axes[1, j].set_ylabel("Tx power (W)")
    axes[0, j].set_ylim(bottom=0); axes[1, j].set_ylim(bottom=0)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=6, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(f"{OUT}/fig_sweeps.pdf"); plt.close(fig)
print(sorted(os.listdir(OUT)))

# ---------------------------------------------------------------- extra figures (extended paper)
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Polygon

def _arrow(ax, p, q, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=kw.pop("style", "-|>"), mutation_scale=7, lw=kw.pop("lw", .8), **kw))

# System model schematic (single column)
fig, ax = plt.subplots(figsize=(3.4, 2.7)); ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
for x in (2, 5, 8):
    ax.add_patch(Ellipse((x, 7.0), 1.2, .55, fc="#9ecae1", ec="k", lw=.6)); ax.add_patch(Ellipse((x, 7.0), .35, .35, fc="#3182bd", ec="k", lw=.4))
ax.text(.2, 7.7, "LEO satellites (300 km)", fontsize=7, ha="left")
hx = [1.8, 4.0, 6.2, 8.4]
for x in hx:
    ax.add_patch(Polygon([[x - .45, 3.9], [x + .45, 3.9], [x, 4.6]], fc="#fdae6b", ec="k", lw=.6))
ax.text(.2, 5.0, "HAPS (20 km)", fontsize=7, ha="left")
rng_ = np.random.default_rng(3)
for cx, n in [(1.6, 5), (4.0, 7), (6.4, 6), (8.6, 4)]:
    ax.scatter(cx + rng_.normal(0, .35, n), .6 + rng_.normal(0, .15, n), s=6, c="#2ca02c", edgecolor="k", lw=.2, zorder=3)
ax.plot([0, 10], [.2, .2], color="#555", lw=1); ax.text(.2, -.1, "Ground: villages around Qusin", fontsize=7, va="top")
for x, h in [(2, 1.8), (2, 4.0), (5, 4.0), (5, 6.2), (8, 8.4), (8, 6.2)]:
    _arrow(ax, (x, 6.7), (h, 4.65), color="#08519c", ls="--")
ax.text(9.9, 5.9, "tier 1:\nbackhaul", fontsize=6.5, color="#08519c", ha="right")
for h, cx in zip(hx, [1.6, 4.0, 6.4, 8.6]):
    _arrow(ax, (h, 3.85), (cx, 1.0), color="#a63603")
ax.text(9.9, 2.2, "tier 2:\naccess\n(spot beams)", fontsize=6.5, color="#a63603", ha="right")
ax.text(5, 1.55, "terrestrial network down", fontsize=6.5, ha="center", style="italic", color="#b30000")
fig.tight_layout(pad=.2); fig.savefig(f"{OUT}/fig_system.pdf"); plt.close(fig)

# Workflow pipeline (double column)
fig, ax = plt.subplots(figsize=(7.16, 1.75)); ax.set_xlim(0, 14.4); ax.set_ylim(0, 3.6); ax.axis("off")
boxes = [("Public data\n(village coordinates,\n2017 population)", "#deebf7"), ("Topology\ngenerator\n(users, HAPS, LEO)", "#deebf7"),
         ("Radio model v2\n(beams, sub-bands,\ncapacity, backhaul)", "#fee6ce"), ("Q-learning\ntraining\n(20\\,000 episodes)", "#fcbba1"),
         ("Evaluation\n(100 fading draws,\n8 methods)", "#e5f5e0"), ("Metrics\n(outage, P5 rate,\npower, blocking)", "#e5f5e0"), ("Paired bootstrap\nCI over 30\ntopologies", "#efedf5")]
xs = np.linspace(.2, 12.5, len(boxes))
for (t, c), x in zip(boxes, xs):
    ax.add_patch(FancyBboxPatch((x, 1.4), 1.75, 1.6, boxstyle="round,pad=0.03", fc=c, ec="k", lw=.6))
    ax.text(x + .875, 2.2, t.replace("\\,", " "), fontsize=6.3, ha="center", va="center")
for a, b in zip(xs[:-1], xs[1:]): _arrow(ax, (a + 1.8, 2.2), (b - .02, 2.2))
ax.add_patch(FancyBboxPatch((xs[3], .1), 1.75, .75, boxstyle="round,pad=0.03", fc="#fff7bc", ec="k", lw=.6))
ax.text(xs[3] + .875, .48, "Baselines (7):\nrule-based heuristics", fontsize=6.3, ha="center", va="center")
_arrow(ax, (xs[3] + 1.8, .5), (xs[4] + .5, 1.38))
fig.tight_layout(pad=.2); fig.savefig(f"{OUT}/fig_workflow.pdf"); plt.close(fig)

# Per-topology outage distribution
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=True); rg = np.random.default_rng(5)
for ax, n in zip(axes, [30, 45]):
    for i, m in enumerate(METHODS):
        o = np.array(raw[n][m]["outage"]); ax.scatter(i + rg.uniform(-.25, .25, o.size), o, s=7, color=COL[m], alpha=.65, edgecolor="none")
        ax.scatter(i, o.mean(), marker="D", s=22, color="k", zorder=5)
    ax.set_xticks(range(8)); ax.set_xticklabels(SH, rotation=45, ha="right", fontsize=6.5); ax.set_title(f"{n} users", fontsize=7.5)
    ax.grid(axis="x", visible=False); ax.set_ylim(-3, 105)
axes[0].set_ylabel("Outage per topology (%)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_strip.pdf"); plt.close(fig)
print("extra figures done")
