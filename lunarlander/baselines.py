"""Random-agent and hand-written heuristic baselines.

    python -m lunarlander.baselines --episodes 100 --out results/baselines.json
"""
import argparse
import json
import os

import numpy as np
from gymnasium.envs.box2d.lunar_lander import heuristic

from .common import make_env, rollout, summarize


def run(episodes=100, seeds=(0, 1, 2, 3, 4)):
    out = {}
    for name in ("random", "heuristic"):
        per_seed = []
        for s in seeds:
            env = make_env()
            rng = np.random.default_rng(s)
            if name == "random":
                pol = lambda obs: int(rng.integers(4))
            else:
                pol = lambda obs: heuristic(env.unwrapped, obs)
            rets, _ = rollout(env, pol, episodes, seed=1000 * s + 10_000)
            per_seed.append(summarize(rets))
        out[name] = {
            k: [float(np.mean([p[k] for p in per_seed])), float(np.std([p[k] for p in per_seed]))]
            for k in per_seed[0]
        }
        print(name, out[name])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", default="results/baselines.json")
    a = ap.parse_args()
    res = run(a.episodes)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
