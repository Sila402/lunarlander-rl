"""Generate the figures used in the report (report/figures/*.pdf).

    python make_report_figures.py            # needs results/ (all experiments) and videos/ppo_main_seed0_ep0.mp4
"""
import glob
import json
import os

import imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R, OUT = "results", "report/figures"
os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# validated categorical slots 1-3 (blue, orange, aqua) + line styles as secondary encoding
COL = {"dqn": "#2a78d6", "ddqn": "#eb6834", "ppo": "#1baf7a"}
LS = {"dqn": "-", "ddqn": "--", "ppo": "-."}
NAME = {"dqn": "DQN", "ddqn": "Double DQN", "ppo": "PPO"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})
BASE = json.load(open(f"{R}/baselines.json"))


def curves(tag, m):
    runs = [pd.read_csv(f) for f in sorted(glob.glob(f"{R}/{tag}/{m}/seed*_eval.csv"))]
    n = min(len(r) for r in runs)
    x = runs[0].step.values[:n]
    Y = np.stack([r.mean_return.values[:n] for r in runs])
    return x, Y.mean(0), Y.std(0)


def finals(tag, m):
    return np.array([json.load(open(f))["mean_return"] for f in sorted(glob.glob(f"{R}/{tag}/{m}/seed*_final.json"))])


def ref_lines(ax):
    ax.axhline(BASE["random"]["mean_return"][0], color=MUTED, ls=":", lw=1)
    ax.axhline(BASE["heuristic"]["mean_return"][0], color=INK, ls=(0, (1, 3)), lw=1)
    ax.axhline(200, color=GRID, lw=1.2, zorder=0)


# ---- Fig: main learning curves + per-seed final returns ------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.7, 1]})
for m in ("dqn", "ddqn", "ppo"):
    x, mu, sd = curves("main", m)
    a.plot(x / 1e6, mu, color=COL[m], ls=LS[m], lw=1.6, label=NAME[m])
    a.fill_between(x / 1e6, mu - sd, mu + sd, color=COL[m], alpha=0.15, lw=0)
ref_lines(a)
a.text(1.0, BASE["random"]["mean_return"][0] + 8, "random agent", ha="right", color=MUTED, fontsize=7)
a.text(0.01, BASE["heuristic"]["mean_return"][0] + 10, "heuristic controller", ha="left", color=INK, fontsize=7)
a.set(xlabel="Environment steps (millions)", ylabel="Greedy evaluation return", ylim=(-350, 330))
a.set_title("(a) Learning curves (mean ± std, 5 seeds)", fontsize=8, loc="left")
a.legend(loc="center right", bbox_to_anchor=(1.0, 0.40), fontsize=7)
rng = np.random.default_rng(0)
for i, m in enumerate(("dqn", "ddqn", "ppo")):
    f = finals("main", m)
    b.scatter(i + rng.uniform(-0.08, 0.08, len(f)), f, s=22, color=COL[m], edgecolor="#fcfcfb", linewidth=0.8, zorder=3)
    b.hlines(f.mean(), i - 0.28, i + 0.28, color=INK, lw=1.4, zorder=4)
ref_lines(b)
b.set_xticks(range(3), [NAME[m] for m in ("dqn", "ddqn", "ppo")])
b.set(ylabel="Final return (100 episodes)", xlim=(-0.6, 2.6), ylim=(-350, 330))
b.set_title("(b) Final return per seed", fontsize=8, loc="left")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_main.pdf")
plt.close(fig)

# ---- Fig: ablations -----------------------------------------------------------------------
panels = [
    ("(a) DDQN: ε decay per step", "ddqn", [("main", "0.99995 (main)"), ("eps_fast", "0.9998 (fast)"), ("eps_slow", "0.999995 (slow)")]),
    ("(b) DDQN: learning rate α", "ddqn", [("main", "5e-4 (main)"), ("lr_1e-3", "1e-3"), ("lr_1e-4", "1e-4")]),
    ("(c) DDQN: γ and reward shaping", "ddqn", [("main", "γ=0.99, no shaping (main)"), ("gamma_0.999", "γ=0.999"), ("shaped", "extra shaping")]),
    ("(d) PPO: γ, λ and entropy bonus", "ppo", [("main", "γ=0.999 (main)"), ("ppo_gamma_0.99", "γ=0.99, λ=0.95"), ("ppo_ent_0", "entropy coef. 0")]),
]
sty = [(INK, "-"), ("#eb6834", "--"), ("#1baf7a", "-.")]
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey=True)
for ax, (title, m, cfgs) in zip(axs.ravel(), panels):
    for (tag, lab), (c, ls) in zip(cfgs, sty):
        x, mu, sd = curves(tag, m)
        ax.plot(x / 1e6, mu, color=c, ls=ls, lw=1.5, label=lab)
        ax.fill_between(x / 1e6, mu - sd, mu + sd, color=c, alpha=0.10, lw=0)
    ref_lines(ax)
    ax.set_title(title, fontsize=8, loc="left")
    ax.legend(loc="lower right", fontsize=6.5)
    ax.set_ylim(-450, 330)
for ax in axs[1]:
    ax.set_xlabel("Environment steps (millions)")
for ax in axs[:, 0]:
    ax.set_ylabel("Greedy evaluation return")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_ablation.pdf")
plt.close(fig)

# ---- Fig: environment rendering (frames of a trained PPO landing) -----------------------------
frames = [f for f in imageio.get_reader("videos/ppo_main_seed0_ep0.mp4")]
idx = [0, 90, 200, len(frames) - 1]
fig, axs = plt.subplots(1, 4, figsize=(7.2, 1.55))
for ax, i in zip(axs, idx):
    ax.imshow(frames[i][:, :, :])
    ax.set_title(f"t = {i}", fontsize=7, color=MUTED)
    ax.axis("off")
fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.01, wspace=0.03)
fig.savefig(f"{OUT}/fig_env.pdf", dpi=200)
plt.close(fig)
print("figures written to", OUT)
