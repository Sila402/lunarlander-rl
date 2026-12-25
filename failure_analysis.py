"""How do the trained agents end their episodes? (failure analysis for the report and website)

    python failure_analysis.py                      # all methods with results; writes figures/failure_analysis.csv

Replays the final evaluation (100 episodes per seed, seeds 100000+k, greedy policy) of every trained agent
and sorts each episode by how it ended:
  landed on pad   - came to rest (+100) between the flags (|x| <= 0.2)
  landed off pad  - came to rest outside the flags
  crashed         - the body touched the ground (-100)
  flew away       - left the viewport, |x| >= 1 (-100)
  time limit      - still flying after 1000 steps (usually hovering)
The replayed mean return is compared with seed<k>_final.json. On the machine that trained the agent they are
equal; on another operating system Box2D can round differently, so the episodes (and the numbers) differ a little:
run it where the results were produced.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from lunarlander.common import make_env
from record import load_policy

OUTCOMES = ["landed on pad", "landed off pad", "crashed", "flew away", "time limit"]
RUNS = [("main", "qlearning", "Q-learning (one-step)"), ("main", "sarsa", "SARSA (one-step)"),
        ("lambda", "qlearning", "Q(lambda)"), ("lambda", "sarsa", "SARSA(lambda)"),
        ("approx", "approxq", "Approx. Q(lambda)"), ("approx", "approxsarsa", "Approx. SARSA(lambda)"),
        ("main", "dqn", "DQN"), ("main", "ddqn", "Double DQN"), ("main", "ppo", "PPO"),
        (None, "random", "Random"), (None, "heuristic", "Heuristic")]


def episode(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    ret, n, done = 0.0, 0, False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        ret += info["raw_reward"]
        n += 1
        done = term or trunc
    if not term:
        out = "time limit"
    elif abs(obs[0]) >= 1.0:
        out = "flew away"
    elif env.unwrapped.game_over:
        out = "crashed"
    else:
        out = "landed on pad" if abs(obs[0]) <= 0.2 else "landed off pad"
    return out, ret, n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--episodes", type=int, default=100)
    a = ap.parse_args()
    rows = []
    for tag, method, name in RUNS:
        seeds = range(5) if tag is None else sorted(
            int(os.path.basename(f)[4:].split("_")[0]) for f in glob.glob(f"{a.root}/{tag}/{method}/seed*_final.json"))
        if not seeds:
            continue
        counts, rets, lens = {o: 0 for o in OUTCOMES}, [], []
        for s in seeds:
            env = make_env()
            policy = load_policy(method, tag, s, a.root, env)
            base = 100_000 if tag is not None else 10_000 + 1000 * s
            r_seed = []
            for k in range(a.episodes):
                out, ret, n = episode(env, policy, base + k)
                counts[out] += 1
                r_seed.append(ret)
                lens.append(n)
            rets.append(np.mean(r_seed))
            if tag is not None:
                ref = json.load(open(f"{a.root}/{tag}/{method}/seed{s}_final.json"))["mean_return"]
                if abs(ref - np.mean(r_seed)) > 1e-6:
                    print(f"  note: {name} seed {s}: replay {np.mean(r_seed):.1f} vs training machine {ref:.1f}")
        total = sum(counts.values())
        rows.append({"method": name, "seeds": len(seeds), "mean_return": float(np.mean(rets)),
                     **{o: 100.0 * counts[o] / total for o in OUTCOMES}, "mean_length": float(np.mean(lens))})
        print(f"{name:22s} " + "  ".join(f"{o}: {100*counts[o]/total:5.1f}%" for o in OUTCOMES), flush=True)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{a.out}/failure_analysis.csv", index=False, float_format="%.1f")
    print(f"saved {a.out}/failure_analysis.csv")
