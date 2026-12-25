"""Tabular Q-learning and SARSA (optionally with eligibility traces) on a discretised LunarLander state.

State discretisation  phi: R^8 -> {0, ..., K-1}
  Each continuous variable s_i is clipped to [lo_i, hi_i] and split into n_i equal-width bins;
  the two leg-contact flags are already binary. The bin indices are combined into one integer.

One-step updates (lam = 0):
  Q-learning (off-policy):  Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
  SARSA      (on-policy):   Q(s,a) <- Q(s,a) + alpha * [ r + gamma * Q(s',a') - Q(s,a) ],  a' ~ eps-greedy
The bootstrap term is dropped only when s' is terminal (crash, out of view, landed),
not when the episode is truncated by the 1000-step time limit.

Eligibility traces (lam > 0), replacing traces:
  delta = target - Q(s,a);  e(s,a) <- 1;  Q(x,b) <- Q(x,b) + alpha * delta * e(x,b) for all traced (x,b);
  e <- gamma * lam * e.  SARSA(lam) keeps the traces; Watkins's Q(lam) clears them after an exploratory
  (non-greedy) action, since the Q-learning target assumes greedy behaviour from then on.

Step size: constant alpha, or alpha(s,a) = max(alpha_min, N(s,a)^(-alpha_omega)) with N the visit count.
Exploration: eps-greedy with per-episode exponential decay  eps_k = max(eps_min, eps_0 * d^k),
optionally with optimistic initial values Q_0 = q_init.
"""
import time

import numpy as np
import torch

from .common import make_env, rollout, set_seed, summarize

# Order of the 6 continuous variables in the observation: x, y, vx, vy, theta, omega.
VAR_NAMES = ("x", "y", "vx", "vy", "theta", "omega")
DEFAULTS = dict(
    total_steps=3_000_000, alpha=0.1, gamma=0.99,
    eps_start=1.0, eps_min=0.01, eps_decay=0.9995,          # per episode
    bins=(6, 6, 6, 6, 6, 6),                                 # bins per continuous variable
    lows=(-1.0, -0.1, -1.5, -2.0, -0.8, -1.5),
    highs=(1.0, 1.5, 1.5, 0.5, 0.8, 1.5),
    lam=0.0,                     # eligibility-trace decay; 0 = one-step Q-learning / SARSA
    trace_min=0.01,              # traces below this are dropped
    alpha_schedule="const",      # "const" or "visits"
    alpha_omega=0.5, alpha_min=0.02,
    q_init=0.0,                  # initial value of every Q(s,a); > 0 is optimistic
    sarsa=False, shaping=None, eval_every=100_000, eval_episodes=20,
)


class Discretizer:
    """phi(s): clip each continuous variable to [lo, hi], cut into equal bins, add the 2 leg flags."""

    def __init__(self, bins, lows, highs):
        self.bins = np.asarray(bins, dtype=np.int64)
        # inner edges of each variable (n_i - 1 edges give n_i bins)
        self.edges = [np.linspace(lo, hi, n + 1)[1:-1] for n, lo, hi in zip(bins, lows, highs)]
        # mixed-radix multipliers: 6 continuous variables, then 2 binary leg flags
        radix = list(self.bins) + [2, 2]
        self.mult = np.cumprod([1] + radix[1:][::-1])[::-1].astype(np.int64)
        self.n_states = int(np.prod(radix))

    def __call__(self, obs):
        idx = [int(np.searchsorted(e, obs[i], side="right")) for i, e in enumerate(self.edges)]
        idx += [int(obs[6] > 0.5), int(obs[7] > 0.5)]
        return int(np.dot(idx, self.mult))


def train(seed, **over):
    cfg = {**DEFAULTS, **over}
    for k in ("bins", "lows", "highs"):
        cfg[k] = tuple(cfg[k])
    set_seed(seed)
    rng = np.random.default_rng(seed)
    env = make_env(shaping=cfg["shaping"], gamma=cfg["gamma"])
    eval_env = make_env()
    env.action_space.seed(seed)
    phi = Discretizer(cfg["bins"], cfg["lows"], cfg["highs"])
    n_act = env.action_space.n
    Q = np.full((phi.n_states, n_act), float(cfg["q_init"]), dtype=np.float64)
    visits = np.zeros(phi.n_states, dtype=np.int64)
    alpha, gamma, lam, sarsa = cfg["alpha"], cfg["gamma"], cfg["lam"], cfg["sarsa"]
    use_visits = cfg["alpha_schedule"] == "visits"
    if use_visits:
        N = np.zeros((phi.n_states, n_act), dtype=np.int64)
        a_omega, a_min = cfg["alpha_omega"], cfg["alpha_min"]
    # eligibility traces: parallel arrays of (state, action, trace value)
    tr_s = np.zeros(0, np.int64); tr_a = np.zeros(0, np.int64); tr_e = np.zeros(0)

    def act(s, eps):
        if rng.random() < eps:
            return int(rng.integers(n_act))
        q = Q[s]
        return int(rng.choice(np.flatnonzero(q == q.max())))  # random tie-breaking

    greedy = lambda o: int(np.argmax(Q[phi(o)]))
    train_log, eval_log = [], []
    step, ep, next_eval, t0 = 0, 0, cfg["eval_every"], time.time()
    eps = cfg["eps_start"]
    name = "sarsa" if sarsa else "qlearning"
    obs, _ = env.reset(seed=seed)
    while step < cfg["total_steps"]:
        s = phi(obs)
        a = act(s, eps)
        done, ep_ret = False, 0.0
        if lam > 0:
            tr_s, tr_a, tr_e = tr_s[:0], tr_a[:0], tr_e[:0]
        while not done:
            obs2, r, term, trunc, info = env.step(a)
            ep_ret += info["raw_reward"]
            step += 1
            s2 = phi(obs2)
            visits[s] += 1
            if sarsa:
                a2 = act(s2, eps)
                nxt = Q[s2, a2]
            else:
                nxt = Q[s2].max()
            target = r + (0.0 if term else gamma * nxt)
            if use_visits:
                N[s, a] += 1
            if lam == 0:
                lr = max(a_min, N[s, a] ** -a_omega) if use_visits else alpha
                Q[s, a] += lr * (target - Q[s, a])
            else:
                delta = target - Q[s, a]
                keep = ~((tr_s == s) & (tr_a == a))                      # replacing trace
                tr_s = np.append(tr_s[keep], s); tr_a = np.append(tr_a[keep], a); tr_e = np.append(tr_e[keep], 1.0)
                lr = np.maximum(a_min, N[tr_s, tr_a] ** -a_omega) if use_visits else alpha
                Q[tr_s, tr_a] += lr * delta * tr_e
            done = term or trunc
            if not done:
                s = s2
                a = a2 if sarsa else act(s2, eps)
                if lam > 0:
                    if not sarsa and Q[s2, a] < Q[s2].max():                 # Watkins: exploratory action
                        tr_s, tr_a, tr_e = tr_s[:0], tr_a[:0], tr_e[:0]
                    else:
                        tr_e = tr_e * (gamma * lam)
                        live = tr_e >= cfg["trace_min"]
                        tr_s, tr_a, tr_e = tr_s[live], tr_a[live], tr_e[live]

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
    final["mean_length"] = float(lens.mean())
    final["train_time_s"] = time.time() - t0
    final["episodes"] = ep
    final["n_states"] = phi.n_states
    final["states_visited"] = int((visits > 0).sum())
    return dict(train=train_log, eval=eval_log, final=final, model={"Q": torch.from_numpy(Q.astype(np.float32))}, cfg=cfg)
