"""Videos of one agent at different stages of training (needs train_stages.py to have run).

    python make_stage_videos.py --stats       # 100-episode evaluation of every stage -> figures/table_stages.csv
    python make_stage_videos.py               # the same episode at each stage -> docs/videos/stage_*.mp4 and .gif

Every stage plays the same evaluation episode (same terrain and same initial push).
"""
import argparse
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import imageio
import numpy as np
import pandas as pd
import torch
from PIL import Image

from failure_analysis import OUTCOMES, episode
from lunarlander.approx import DEFAULTS, TileCoder
from lunarlander.common import make_env

STAGES = [(100_000, "early"), (500_000, None), (1_000_000, "middle"), (3_000_000, None), (6_000_000, "final")]
SRC, OUT = "results/stages/approxq", "docs/videos"


def load_stage(step, seed=0):
    d = torch.load(f"{SRC}/seed{seed}_step{step}.pt", map_location="cpu")
    tc = TileCoder(*(DEFAULTS[k] for k in ("tilings", "bins", "lows", "highs")))
    W = np.zeros((tc.n_features, 4), dtype=np.float32)
    W[d["rows"].numpy()] = d["W"].numpy()
    return (lambda obs: int(W[tc(obs)].sum(0).argmax())), d


def save_gif(path, frames, fps=50, width=400):
    """Every second frame, smaller: plays at the right speed inside the README."""
    ims = [Image.fromarray(f).resize((width, round(width * f.shape[0] / f.shape[1])), Image.LANCZOS)
           .quantize(32, dither=Image.Dither.NONE) for f in frames[::2]]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=2000 // fps, loop=0, optimize=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--steps", type=int, nargs="*", help="only these stages")
    ap.add_argument("--episode", type=int, default=3, help="evaluation episode shown in the videos")
    a = ap.parse_args()
    stages = [s for s in STAGES if not a.steps or s[0] in a.steps]
    if a.stats:
        rows = []
        for step, name in stages:
            env, (pol, d) = make_env(), load_stage(step)
            res = [episode(env, pol, 100_000 + k) for k in range(100)]
            rets = np.array([r[1] for r in res])
            rows.append({"step": step, "stage": name or "", "episode": d["episode"], "eps": round(d["eps"], 3),
                         "mean_return": round(rets.mean(), 1), "success_%": 100 * (rets >= 200).mean(),
                         **{o: sum(r[0] == o for r in res) for o in OUTCOMES}})
            print(rows[-1], [(r[0], round(r[1])) for r in res[:6]], flush=True)
        if not a.steps:
            pd.DataFrame(rows).to_csv("figures/table_stages.csv", index=False)
        raise SystemExit
    for step, name in stages:
        if not name:
            continue
        env, (pol, d) = make_env(render_mode="rgb_array"), load_stage(step)
        obs, _ = env.reset(seed=100_000 + a.episode)
        frames, ret, done = [env.render()], 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(pol(obs))
            ret += info["raw_reward"]
            frames.append(env.render())
            done = term or trunc
        frames += [frames[-1]] * 50                       # hold the last frame for one second
        imageio.mimsave(f"{OUT}/stage_{name}.mp4", frames, fps=50, macro_block_size=8, quality=6)
        save_gif(f"{OUT}/stage_{name}.gif", frames)
        print(f"{name}: step {step}, return {ret:.1f}, {len(frames) / 50:.1f} s")
