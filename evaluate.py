"""Evaluate a trained agent: 100 greedy episodes on the seeds of the reported final evaluation (100000 + k).

    python evaluate.py --method ppo --tag main --seed 0
    python evaluate.py --method approxq --tag approx --seed 0
"""
import argparse
import json
import os

import torch

from lunarlander.common import make_env, rollout, summarize
from record import load_policy

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True,
                    choices=["dqn", "ddqn", "ppo", "qlearning", "sarsa", "approxq", "approxsarsa"])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--root", default="results")
    a = ap.parse_args()
    env = make_env()
    with torch.no_grad():
        rets, lens = rollout(env, load_policy(a.method, a.tag, a.seed, a.root, env), a.episodes, seed=100_000)
    s = summarize(rets)
    print(f"{a.method} [{a.tag}] seed {a.seed}, {a.episodes} episodes: return {s['mean_return']:.1f} "
          f"+- {s['std_return']:.1f}, success {100 * s['success_rate']:.0f}%, length {lens.mean():.0f}")
    saved = json.load(open(os.path.join(a.root, a.tag, a.method, f"seed{a.seed}_final.json")))
    print(f"stored result of the training run: return {saved['mean_return']:.1f}, "
          f"success {100 * saved['success_rate']:.0f}%")
