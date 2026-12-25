"""Videos for the project website (docs/videos): for each agent, find a final-evaluation episode with the
outcome we want to show (see failure_analysis.py) and record it.

    python make_site_videos.py
"""
import os, sys
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import imageio
from lunarlander.common import make_env
from record import load_policy
from failure_analysis import episode

ROOT, OUT = "results", "docs/videos"
os.makedirs(OUT, exist_ok=True)
WANT = [
    ("qlearning", "lambda", 3, "landed on pad", "qlambda_landed"),
    ("qlearning", "lambda", 3, "landed off pad", "qlambda_offpad"),
    ("qlearning", "lambda", 3, "crashed", "qlambda_crash"),
    ("sarsa", "lambda", 0, "landed on pad", "sarsalambda_landed"),
    ("sarsa", "lambda", 0, "landed off pad", "sarsalambda_offpad"),
    ("approxq", "approx", 0, "landed on pad", "approxq_landed"),
    ("approxq", "approx", 0, "landed off pad", "approxq_offpad"),
    ("approxq", "approx", 0, "crashed", "approxq_crash"),
    ("approxsarsa", "approx", 0, "landed on pad", "approxsarsa_landed"),
    ("qlearning", "main", 0, "crashed", "qonestep_crash"),
    ("sarsa", "main", 0, "crashed", "sarsaonestep_crash"),
    ("dqn", "main", 0, "time limit", "dqn_hover"),
    ("ddqn", "main", 0, "landed on pad", "ddqn_landed"),
    ("ddqn", "main", 0, "time limit", "ddqn_hover"),
    ("ppo", "main", 0, "landed on pad", "ppo_landed"),
    ("random", None, 0, "crashed", "random_crash"),
    ("heuristic", None, 0, "landed on pad", "heuristic_landed"),
]
for method, tag, seed, want, name in WANT:
    env = make_env()
    pol = load_policy(method, tag, seed, ROOT, env)
    base = 100_000 if tag else 10_000 + 1000 * seed
    k = next((k for k in range(100) if episode(env, pol, base + k)[0] == want), None)
    if k is None:
        print("NOT FOUND", name); continue
    renv = make_env(render_mode="rgb_array")
    pol = load_policy(method, tag, seed, ROOT, renv)
    obs, _ = renv.reset(seed=base + k)
    frames, ret, done = [renv.render()], 0.0, False
    while not done:
        obs, r, term, trunc, info = renv.step(pol(obs))
        ret += info["raw_reward"]; frames.append(renv.render()); done = term or trunc
    # real time (50 fps); episodes that run to the time limit are shown at 2x speed
    fast = len(frames) > 600
    if fast:
        frames = frames[::2]
    fps = 50
    imageio.mimsave(f"{OUT}/{name}.mp4", frames, fps=fps, macro_block_size=8, quality=6)
    print(f"{name}: episode {k}, return {ret:.1f}, frames {len(frames)}, {'2x' if fast else '1x'}")
