"""Approximate (linear) Q-learning and SARSA with tile coding and eligibility traces.

Approximate Q-learning (course: Reinforcement Learning II) replaces the table by a linear function of
binary features:  Q(s,a) = sum_f w[f,a] * x_f(s).  The features come from tile coding: T overlapping
grids ("tilings") over the six continuous variables, each shifted by a different offset, combined with
the two leg flags. Exactly one tile per tiling is active, so Q(s,a) is the sum of T weights. Nearby
states share most of their tiles, so what is learned in one state carries over to its neighbours,
which a table (one row per cell) cannot do.

Update (semi-gradient TD with replacing traces on the active features):
  delta = target - Q(s,a)
  e[f,a] <- 1 for the T active features f of s;  w <- w + (alpha / T) * delta * e;  e <- gamma * lam * e
  target = r + gamma * max_a' Q(s',a')   (Q-learning; traces cleared after exploratory actions, Watkins)
  target = r + gamma * Q(s',a')          (SARSA, a' the epsilon-greedy action actually taken)
"""
import time

import numpy as np
import torch

from .common import make_env, rollout, set_seed, summarize

DEFAULTS = dict(
    total_steps=3_000_000, alpha=0.1, gamma=0.99, lam=0.9, trace_min=0.01,
    eps_start=1.0, eps_min=0.01, eps_decay=0.9995,
    tilings=8, bins=6,                                     # bins per variable in each tiling
    lows=(-1.0, -0.1, -1.5, -2.0, -0.8, -1.5),
    highs=(1.0, 1.5, 1.5, 0.5, 0.8, 1.5),
    sarsa=False, eval_every=100_000, eval_episodes=20,
)


class TileCoder:
    """T tilings of a 6-D box, each with (bins+1)^6 tiles, offset by (1,3,5,7,9,11)/T of a tile width,
    times 4 leg-contact combinations. Returns the T active feature indices of an observation."""

    def __init__(self, tilings, bins, lows, highs):
        self.T, self.n = tilings, bins
        self.lo = np.asarray(lows, dtype=np.float64)
        self.scale = bins / (np.asarray(highs, dtype=np.float64) - self.lo)       # tiles per unit
        odd = np.array([1, 3, 5, 7, 9, 11], dtype=np.float64)
        self.off = (np.arange(tilings)[:, None] * odd[None, :] / tilings) % 1.0     # (T, 6), in tile widths
        side = bins + 1
        self.mult = side ** np.arange(5, -1, -1)                                     # mixed radix over 6 dims
        self.per_tiling = side ** 6
        self.base = np.arange(tilings) * self.per_tiling
        self.n_features = tilings * self.per_tiling * 4

    def __call__(self, obs):
        z = (np.asarray(obs[:6], dtype=np.float64) - self.lo) * self.scale          # position in tile units
        idx = np.clip(np.floor(z[None, :] + self.off).astype(np.int64), 0, self.n)  # (T, 6)
        legs = int(obs[6] > 0.5) * 2 + int(obs[7] > 0.5)
        return (self.base + idx @ self.mult) * 4 + legs                             # (T,)


def pack(W, n_features):
    """Weights as a saveable dict: only the features that were ever updated."""
    rows = np.flatnonzero(np.abs(W).sum(1) > 0)
    return {"rows": torch.from_numpy(rows), "W": torch.from_numpy(W[rows]), "n_features": n_features}


def train(seed, on_snapshot=None, snapshot_steps=(), **over):
    """on_snapshot(step, episode, eps, model) is called at each step in snapshot_steps; it does not
    touch the random generators, so a run with snapshots learns exactly the same as one without."""
    cfg = {**DEFAULTS, **over}
    snapshot_steps = set(snapshot_steps)
    for k in ("lows", "highs"):
        cfg[k] = tuple(cfg[k])
    set_seed(seed)
    rng = np.random.default_rng(seed)
    env, eval_env = make_env(gamma=cfg["gamma"]), make_env()
    env.action_space.seed(seed)
    tc = TileCoder(cfg["tilings"], cfg["bins"], cfg["lows"], cfg["highs"])
    n_act = env.action_space.n
    W = np.zeros((tc.n_features, n_act), dtype=np.float32)
    Wf = W.reshape(-1)                                   # flat view: key = feature * n_act + action
    seen = np.zeros(tc.n_features, dtype=bool)
    a_step = cfg["alpha"] / tc.T
    gamma, lam, sarsa = cfg["gamma"], cfg["lam"], cfg["sarsa"]
    keys = np.zeros(0, np.int64); ev = np.zeros(0)       # eligibility traces of (feature, action) pairs

    q = lambda F: W[F].sum(0)

    def act(F, eps):
        if rng.random() < eps:
            return int(rng.integers(n_act))
        v = q(F)
        return int(rng.choice(np.flatnonzero(v == v.max())))

    greedy = lambda o: int(np.argmax(q(tc(o))))
    train_log, eval_log = [], []
    step, ep, next_eval, t0 = 0, 0, cfg["eval_every"], time.time()
    eps = cfg["eps_start"]
    name = "approx-sarsa" if sarsa else "approx-q"
    obs, _ = env.reset(seed=seed)
    while step < cfg["total_steps"]:
        F = tc(obs)
        a = act(F, eps)
        done, ep_ret = False, 0.0
        keys, ev = keys[:0], ev[:0]
        while not done:
            obs2, r, term, trunc, info = env.step(a)
            ep_ret += info["raw_reward"]
            step += 1
            seen[F] = True
            F2 = tc(obs2)
            q2 = q(F2)
            if sarsa:
                a2 = act(F2, eps)
                nxt = q2[a2]
            else:
                nxt = q2.max()
            delta = r + (0.0 if term else gamma * nxt) - W[F, a].sum()
            # replacing traces: the active pairs get e = 1, older entries of the same pair are dropped
            new = F * n_act + a
            keep = ~np.isin(keys, new)
            keys = np.concatenate([keys[keep], new]); ev = np.concatenate([ev[keep], np.ones(len(new))])
            Wf[keys] += (a_step * delta * ev).astype(np.float32)
            done = term or trunc
            if not done:
                if sarsa:
                    a_next = a2
                else:
                    a_next = act(F2, eps)
                if not sarsa and q(F2)[a_next] < q(F2).max():      # Watkins: exploratory action
                    keys, ev = keys[:0], ev[:0]
                else:
                    ev = ev * (gamma * lam)
                    live = ev >= cfg["trace_min"]
                    keys, ev = keys[live], ev[live]
                F, a = F2, a_next

            if step in snapshot_steps:
                on_snapshot(step, ep, eps, pack(W, tc.n_features))

            if step >= next_eval:
                next_eval += cfg["eval_every"]
                rets, _ = rollout(eval_env, greedy, cfg["eval_episodes"], seed=50_000)
                su = summarize(rets)
                eval_log.append((step, su["mean_return"], su["std_return"], su["success_rate"]))
                print(f"[{name} s{seed}] step {step} ep {ep} eps {eps:.3f} eval {su['mean_return']:.1f} "
                      f"succ {su['success_rate']:.2f} ({time.time()-t0:.0f}s)", flush=True)
        ep += 1
        train_log.append((step, ep, ep_ret))
        eps = max(cfg["eps_min"], cfg["eps_start"] * cfg["eps_decay"] ** ep)
        obs, _ = env.reset()

    rets, lens = rollout(eval_env, greedy, 100, seed=100_000)
    final = summarize(rets)
    final.update(mean_length=float(lens.mean()), train_time_s=time.time() - t0, episodes=ep,
                 n_features=tc.n_features, features_visited=int(seen.sum()))
    return dict(train=train_log, eval=eval_log, final=final, model=pack(W, tc.n_features), cfg=cfg)
