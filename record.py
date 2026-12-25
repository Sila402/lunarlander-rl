"""Record videos of a trained (or baseline) agent landing the lander.

    python record.py --method ppo  --seed 0 --episodes 3          # trained PPO from results/main/ppo/seed0_model.pt
    python record.py --method ddqn --seed 0 --tag main --episodes 3
    python record.py --method random --episodes 3                 # random agent (crashes)
    python record.py --method heuristic --episodes 3
    python record.py --method qlearning --seed 0 --episodes 3   # tabular Q-learning / SARSA

Videos go to videos/<name>_ep<k>.mp4 (title includes the episode return).
Uses the same evaluation seeds as the final evaluation (100000 + k).
"""
import argparse
import json
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # headless rendering (Colab / servers)

import imageio
import numpy as np
import torch
from gymnasium.envs.box2d.lunar_lander import heuristic

from lunarlander.common import make_env
from lunarlander.dqn import QNet
from lunarlander.ppo import ActorCritic
from lunarlander.tabular import Discretizer
from lunarlander.approx import TileCoder


def load_policy(method, tag, seed, root, env):
    if method == "random":
        rng = np.random.default_rng(seed)
        return lambda obs: int(rng.integers(4))
    if method == "heuristic":
        return lambda obs: heuristic(env.unwrapped, obs)
    pre = os.path.join(root, tag, method, f"seed{seed}")
    cfg = json.load(open(pre + "_final.json"))["cfg"]
    sd = torch.load(pre + "_model.pt", map_location="cpu")
    if method in ("qlearning", "sarsa"):
        phi, Q = Discretizer(cfg["bins"], cfg["lows"], cfg["highs"]), sd["Q"].numpy()
        return lambda obs: int(Q[phi(obs)].argmax())
    if method in ("approxq", "approxsarsa"):
        tc = TileCoder(cfg["tilings"], cfg["bins"], cfg["lows"], cfg["highs"])
        W = np.zeros((tc.n_features, 4), dtype=np.float32)
        if "rows" in sd:
            W[sd["rows"].numpy()] = sd["W"].numpy()
        else:
            W = sd["W"].numpy()
        return lambda obs: int(W[tc(obs)].sum(0).argmax())
    hidden = cfg["hidden"]
    if method == "ppo":
        net = ActorCritic(8, 4, hidden)
        net.load_state_dict(sd)
        f = net.pi
    else:
        net = QNet(8, 4, hidden)
        net.load_state_dict(sd)
        f = net
    return lambda obs: int(f(torch.as_tensor(obs, dtype=torch.float32)).argmax())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["dqn", "ddqn", "ppo", "qlearning", "sarsa", "approxq", "approxsarsa", "random", "heuristic"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="videos")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    env = make_env(render_mode="rgb_array")
    policy = load_policy(a.method, a.tag, a.seed, a.root, env)
    name = a.method if a.method in ("random", "heuristic") else f"{a.method}_{a.tag}_seed{a.seed}"
    for k in range(a.episodes):
        obs, _ = env.reset(seed=100_000 + k)
        frames, ret, done = [env.render()], 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            ret += info["raw_reward"]
            frames.append(env.render())
            done = term or trunc
        path = f"{a.out}/{name}_ep{k}.mp4"
        imageio.mimsave(path, frames, fps=a.fps)
        print(f"{path}  return={ret:.1f}  steps={len(frames)-1}")
