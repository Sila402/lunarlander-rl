"""Aggregate results over seeds: learning curves (mean +- std) and a mean +- std table.

    python analyze.py --tag main --methods dqn ddqn ppo
    python analyze.py --tag main eps_fast --methods ddqn   # compare experiments (ablation)
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOLVED = 200.0


def load_eval(tag, method, root):
    runs = []
    for f in sorted(glob.glob(f"{root}/{tag}/{method}/seed*_eval.csv")):
        runs.append(pd.read_csv(f))
    return runs


def episodes_to_converge(root, tag, method):
    """First eval checkpoint (env steps) where mean eval return >= 200, per seed."""
    out = []
    for df in load_eval(tag, method, root):
        hit = df[df.mean_return >= SOLVED]
        out.append(hit.step.iloc[0] if len(hit) else np.nan)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", nargs="+", default=["main"])
    ap.add_argument("--methods", nargs="+", default=["dqn", "ddqn", "ppo"])
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    base = {}
    if os.path.exists(f"{a.root}/baselines.json"):
        base = json.load(open(f"{a.root}/baselines.json"))

    rows, fig_, ax = [], *plt.subplots(figsize=(6.5, 4))
    for tag in a.tag:
        for m in a.methods:
            runs = load_eval(tag, m, a.root)
            if not runs:
                continue
            n = min(len(r) for r in runs)
            x = runs[0].step.values[:n]
            Y = np.stack([r.mean_return.values[:n] for r in runs])
            mu, sd = Y.mean(0), Y.std(0)
            lab = f"{m} [{tag}]" if len(a.tag) > 1 else m
            ax.plot(x, mu, label=f"{lab} (n={len(runs)})")
            ax.fill_between(x, mu - sd, mu + sd, alpha=0.2)

            finals = [json.load(open(f)) for f in sorted(glob.glob(f"{a.root}/{tag}/{m}/seed*_final.json"))]
            conv = np.array(episodes_to_converge(a.root, tag, m), dtype=float)
            g = lambda k: np.array([f[k] for f in finals])
            rows.append({
                "experiment": tag, "method": m, "seeds": len(finals),
                "avg_return": f"{g('mean_return').mean():.1f} ± {g('mean_return').std():.1f}",
                "success_rate_%": f"{100*g('success_rate').mean():.1f} ± {100*g('success_rate').std():.1f}",
                "steps_to_200": (f"{np.nanmean(conv):.0f} ± {np.nanstd(conv):.0f} "
                                 f"({int((~np.isnan(conv)).sum())}/{len(conv)} converged)"
                                 if (~np.isnan(conv)).any() else "never"),
                "train_time_s": f"{g('train_time_s').mean():.0f}",
            })
    for name, st in base.items():
        rows.append({"experiment": "baseline", "method": name, "seeds": 5,
                     "avg_return": f"{st['mean_return'][0]:.1f} ± {st['mean_return'][1]:.1f}",
                     "success_rate_%": f"{100*st['success_rate'][0]:.1f} ± {100*st['success_rate'][1]:.1f}",
                     "steps_to_200": "–", "train_time_s": "–"})
        if name == "random":
            ax.axhline(st["mean_return"][0], color="gray", ls=":", label="random")
        if name == "heuristic":
            ax.axhline(st["mean_return"][0], color="k", ls="--", lw=0.8, label="heuristic")
    ax.axhline(SOLVED, color="green", ls="-", lw=0.6, alpha=0.6)
    ax.set(xlabel="Environment steps", ylabel="Greedy eval return (mean of 20 eps)", title="LunarLander-v3")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    stem = "_".join(a.tag) + "_" + "_".join(a.methods)
    fig_.tight_layout()
    fig_.savefig(f"{a.out}/curves_{stem}.pdf")
    fig_.savefig(f"{a.out}/curves_{stem}.png", dpi=150)

    df = pd.DataFrame(rows)
    df.to_csv(f"{a.out}/table_{stem}.csv", index=False)
    print(df.to_string(index=False))
    with open(f"{a.out}/table_{stem}.tex", "w") as f:
        f.write(df.to_latex(index=False, escape=True))


if __name__ == "__main__":
    main()
