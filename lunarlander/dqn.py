"""DQN / Double DQN from scratch (PyTorch).

Loss (Huber) on  y = r + gamma * (1-done) * Q_target(s', a*),
  DQN:        a* = argmax_a' Q_target(s', a')
  Double DQN: a* = argmax_a' Q_online(s', a')
Exploration: epsilon-greedy, eps_k = max(eps_min, eps_0 * decay**k) with k = env step
(or linear schedule).
"""
import time

import numpy as np
import torch
import torch.nn as nn

from .common import make_env, rollout, set_seed, summarize

DEFAULTS = dict(
    total_steps=300_000, lr=5e-4, gamma=0.99, batch_size=64, buffer_size=100_000,
    learning_starts=1_000, train_freq=4, target_update=1_000, tau=1.0,
    eps_start=1.0, eps_min=0.01, eps_decay=0.99995, eps_schedule="exp",
    hidden=128, double=False, shaping=None, eval_every=10_000, eval_episodes=20,
)


class QNet(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class Replay:
    def __init__(self, size, obs_dim):
        self.o = np.zeros((size, obs_dim), np.float32)
        self.o2 = np.zeros((size, obs_dim), np.float32)
        self.a = np.zeros(size, np.int64)
        self.r = np.zeros(size, np.float32)
        self.d = np.zeros(size, np.float32)
        self.size, self.n, self.i = size, 0, 0

    def add(self, o, a, r, o2, d):
        self.o[self.i], self.a[self.i], self.r[self.i], self.o2[self.i], self.d[self.i] = o, a, r, o2, d
        self.i = (self.i + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, bs):
        idx = np.random.randint(0, self.n, bs)
        t = lambda x: torch.as_tensor(x[idx])
        return t(self.o), t(self.a), t(self.r), t(self.o2), t(self.d)


def epsilon(cfg, step):
    if cfg["eps_schedule"] == "linear":  # decays to eps_min over eps_decay * total_steps
        frac = min(1.0, step / (cfg["eps_decay"] * cfg["total_steps"]))
        return cfg["eps_start"] + frac * (cfg["eps_min"] - cfg["eps_start"])
    return max(cfg["eps_min"], cfg["eps_start"] * cfg["eps_decay"] ** step)


def train(seed, **over):
    cfg = {**DEFAULTS, **over}
    set_seed(seed)
    torch.set_num_threads(1)
    env = make_env(shaping=cfg["shaping"], gamma=cfg["gamma"])
    env.action_space.seed(seed)          # env.action_space.sample() below must be reproducible too
    eval_env = make_env()
    obs_dim, n_act = env.observation_space.shape[0], env.action_space.n
    q, q_t = QNet(obs_dim, n_act, cfg["hidden"]), QNet(obs_dim, n_act, cfg["hidden"])
    q_t.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=cfg["lr"])
    buf = Replay(cfg["buffer_size"], obs_dim)

    greedy = lambda o: int(q(torch.as_tensor(o, dtype=torch.float32)).argmax())
    train_log, eval_log = [], []
    obs, _ = env.reset(seed=seed)
    ep_ret, ep = 0.0, 0
    t0 = time.time()
    for step in range(1, cfg["total_steps"] + 1):
        if np.random.rand() < epsilon(cfg, step):
            a = env.action_space.sample()
        else:
            with torch.no_grad():
                a = greedy(obs)
        obs2, r, term, trunc, info = env.step(a)
        buf.add(obs, a, r, obs2, float(term))  # truncation is not a true terminal
        ep_ret += info["raw_reward"]
        obs = obs2
        if term or trunc:
            ep += 1
            train_log.append((step, ep, ep_ret))
            obs, _ = env.reset()
            ep_ret = 0.0

        if step >= cfg["learning_starts"] and step % cfg["train_freq"] == 0:
            o, a_, r_, o2, d = buf.sample(cfg["batch_size"])
            with torch.no_grad():
                if cfg["double"]:
                    a2 = q(o2).argmax(1, keepdim=True)
                    nxt = q_t(o2).gather(1, a2).squeeze(1)
                else:
                    nxt = q_t(o2).max(1).values
                y = r_ + cfg["gamma"] * (1 - d) * nxt
            pred = q(o).gather(1, a_[:, None]).squeeze(1)
            loss = nn.functional.smooth_l1_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q.parameters(), 10.0)
            opt.step()

        if step % cfg["target_update"] == 0:
            tau = cfg["tau"]
            for p, pt in zip(q.parameters(), q_t.parameters()):
                pt.data.mul_(1 - tau).add_(tau * p.data)

        if step % cfg["eval_every"] == 0:
            with torch.no_grad():
                rets, _ = rollout(eval_env, greedy, cfg["eval_episodes"], seed=50_000)
            s = summarize(rets)
            eval_log.append((step, s["mean_return"], s["std_return"], s["success_rate"]))
            print(f"[dqn s{seed}] step {step} eps {epsilon(cfg, step):.3f} "
                  f"eval {s['mean_return']:.1f} succ {s['success_rate']:.2f} ({time.time()-t0:.0f}s)", flush=True)

    with torch.no_grad():
        rets, lens = rollout(eval_env, greedy, 100, seed=100_000)
    final = summarize(rets)
    final["mean_length"] = float(lens.mean())
    final["train_time_s"] = time.time() - t0
    return dict(train=train_log, eval=eval_log, final=final, model=q.state_dict(), cfg=cfg)
