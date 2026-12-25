"""Figure of the tabular agents for the report (report/figures/fig_tabular.pdf and .png).

    python make_tabular_figure.py          # needs results/main/{qlearning,sarsa} and results/lambda/{qlearning,sarsa}

(a) learning curves of one-step Q-learning / SARSA (3M steps), tabular Q(lambda) / SARSA(lambda) (10M steps)
    and approximate (tile-coding) Q(lambda) / SARSA(lambda) (6M steps; results/approx, skipped if missing),
    mean +- std over 5 seeds of the greedy 20-episode evaluation;
(b) final return (100 episodes) of every seed.
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R, OUT = "results", "report/figures"
os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# method = hue (categorical slots 7 and 4, validated pair), variant = line style (secondary encoding)
COL = {"qlearning": "#6a4ce2", "sarsa": "#f2a600"}
NAME = {"qlearning": "Q-learning", "sarsa": "SARSA"}
VARIANTS = [("main", "one-step", ":", 0.6), ("lambda", "tabular ($\\lambda$)", "--", 0.85), ("approx", "approx. ($\\lambda$)", "-", 1.0)]
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})
BASE = json.load(open(f"{R}/baselines.json"))


def runs_of(tag, m):
    if tag == "approx":
        m = {"qlearning": "approxq", "sarsa": "approxsarsa"}[m]
    return f"{R}/{tag}/{m}"


def curves(tag, m):
    runs = [pd.read_csv(f) for f in sorted(glob.glob(f"{runs_of(tag, m)}/seed*_eval.csv"))]
    n = min(len(r) for r in runs)
    Y = np.stack([r.mean_return.values[:n] for r in runs])
    return runs[0].step.values[:n], Y.mean(0), Y.std(0)


def finals(tag, m):
    return np.array([json.load(open(f))["mean_return"] for f in sorted(glob.glob(f"{runs_of(tag, m)}/seed*_final.json"))])


def ref_lines(ax):
    ax.axhline(BASE["random"]["mean_return"][0], color=MUTED, ls=":", lw=1)
    ax.axhline(BASE["heuristic"]["mean_return"][0], color=INK, ls=(0, (1, 3)), lw=1)
    ax.axhline(200, color=GRID, lw=1.2, zorder=0)


def label(tag, m):
    short = "Q" if m == "qlearning" else "SARSA"
    return {"main": f"{NAME[m]} one-step", "lambda": f"tabular {short}($\\lambda$)", "approx": f"approx. {short}($\\lambda$)"}[tag]


TAGS = [v for v in VARIANTS if glob.glob(f"{R}/{v[0]}/*")]


fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.6, 1.15]})
for tag, _, ls, alpha in TAGS:
    for m in ("qlearning", "sarsa"):
        x, mu, sd = curves(tag, m)
        a.plot(x / 1e6, mu, color=COL[m], ls=ls, lw=1.6, alpha=alpha, label=label(tag, m))
        a.fill_between(x / 1e6, mu - sd, mu + sd, color=COL[m], alpha=0.12 * alpha, lw=0)
ref_lines(a)
a.text(10.0, BASE["random"]["mean_return"][0] + 8, "random agent", ha="right", color=MUTED, fontsize=7)
a.text(10.0, BASE["heuristic"]["mean_return"][0] + 10, "heuristic controller", ha="right", color=INK, fontsize=7)
a.set(xlabel="Environment steps (millions)", ylabel="Greedy evaluation return", ylim=(-440, 330), xlim=(0, 10))
a.set_title("(a) Learning curves (mean ± std, 5 seeds)", fontsize=8, loc="left")
a.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), fontsize=6.5, ncol=2, frameon=True, facecolor="white", edgecolor="none", framealpha=1)

rng = np.random.default_rng(0)
order = [(t, m) for t, *_ in TAGS for m in ("qlearning", "sarsa")]
for i, (tag, m) in enumerate(order):
    f = finals(tag, m)
    hollow = tag == "main"
    b.scatter(i + rng.uniform(-0.08, 0.08, len(f)), f, s=22, color="#fcfcfb" if hollow else COL[m],
              edgecolor=COL[m], linewidth=1.2 if hollow else 0.8, zorder=3)
    b.hlines(f.mean(), i - 0.28, i + 0.28, color=INK, lw=1.4, zorder=4)
ref_lines(b)
TICK = {"main": "1-step", "lambda": "tabular\n$\\lambda$", "approx": "approx.\n$\\lambda$"}
b.set_xticks(range(len(order)), [f"{'Q' if m == 'qlearning' else 'S'}\n{TICK[t]}" for t, m in order])
b.set(ylabel="Final return (100 episodes)", xlim=(-0.6, len(order) - 0.4), ylim=(-440, 330))
b.tick_params(axis="x", labelsize=7)
b.set_title("(b) Final return per seed", fontsize=8, loc="left")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_tabular.pdf")
fig.savefig(f"{OUT}/fig_tabular.png", dpi=200)
print(f"saved {OUT}/fig_tabular.pdf and .png")
