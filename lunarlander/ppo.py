"""PPO-clip (discrete actions) from scratch (PyTorch).

Objective maximised per minibatch:
  L = E[ min(rho_t A_t, clip(rho_t, 1-eps, 1+eps) A_t) ] - c_v (V(s)-R)^2 + c_e H[pi],
  rho_t = pi_theta(a|s) / pi_old(a|s),  A_t from GAE(gamma, lambda).
"""
import time

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .common import make_env, rollout, set_seed, summarize

DEFAULTS = dict(
    total_steps=1_000_000, n_envs=16, n_steps=1024, epochs=4, minibatch=64,
    lr=3e-4, gamma=0.999, gae_lambda=0.98, clip=0.2, vf_coef=0.5, ent_coef=0.01,
    max_grad_norm=0.5, hidden=64, shaping=None, anneal_lr=False,
    eval_every=65_536, eval_episodes=20,
)


def layer(i, o, std=np.sqrt(2)):
    l = nn.Linear(i, o)
    nn.init.orthogonal_(l.weight, std)
    nn.init.zeros_(l.bias)
    return l


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_act, hidden):
        super().__init__()
        self.pi = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(),
                                layer(hidden, n_act, 0.01))
        self.v = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(),
                               layer(hidden, 1, 1.0))

    def dist(self, x):
        return Categorical(logits=self.pi(x))


def train(seed, **over):
    cfg = {**DEFAULTS, **over}
    set_seed(seed)
    torch.set_num_threads(1)
    N, T = cfg["n_envs"], cfg["n_steps"]
    envs = [make_env(shaping=cfg["shaping"], gamma=cfg["gamma"]) for _ in range(N)]
    eval_env = make_env()
    obs_dim, n_act = envs[0].observation_space.shape[0], envs[0].action_space.n
    ac = ActorCritic(obs_dim, n_act, cfg["hidden"])
    opt = torch.optim.Adam(ac.parameters(), lr=cfg["lr"], eps=1e-5)

    obs = np.stack([e.reset(seed=seed * 100 + i)[0] for i, e in enumerate(envs)]).astype(np.float32)
    ep_ret, ep_count = np.zeros(N), 0
    train_log, eval_log = [], []
    greedy = lambda o: int(ac.pi(torch.as_tensor(o, dtype=torch.float32)).argmax())
    n_updates = cfg["total_steps"] // (N * T)
    next_eval, step, t0 = cfg["eval_every"], 0, time.time()

    for upd in range(n_updates):
        if cfg["anneal_lr"]:
            opt.param_groups[0]["lr"] = cfg["lr"] * (1 - upd / n_updates)
        B_o = np.zeros((T, N, obs_dim), np.float32)
        B_a, B_lp = np.zeros((T, N), np.int64), np.zeros((T, N), np.float32)
        B_r, B_d, B_v = np.zeros((T, N), np.float32), np.zeros((T, N), np.float32), np.zeros((T, N), np.float32)
        B_term_v = np.zeros((T, N), np.float32)  # bootstrap value for truncated episodes
        for t in range(T):
            o_t = torch.as_tensor(obs)
            with torch.no_grad():
                d = ac.dist(o_t)
                a = d.sample()
                B_lp[t], B_v[t] = d.log_prob(a).numpy(), ac.v(o_t).squeeze(-1).numpy()
            B_o[t], B_a[t] = obs, a.numpy()
            for i, e in enumerate(envs):
                o2, r, term, trunc, info = e.step(int(a[i]))
                ep_ret[i] += info["raw_reward"]
                B_r[t, i] = r
                if term or trunc:
                    if trunc and not term:  # bootstrap through time-limit truncation
                        with torch.no_grad():
                            B_term_v[t, i] = ac.v(torch.as_tensor(o2, dtype=torch.float32)).item()
                    B_d[t, i] = 1.0
                    ep_count += 1
                    train_log.append((step + (t + 1) * N, ep_count, ep_ret[i]))
                    ep_ret[i] = 0.0
                    o2, _ = e.reset()
                obs[i] = o2
        step += N * T

        with torch.no_grad():
            last_v = ac.v(torch.as_tensor(obs)).squeeze(-1).numpy()
        adv, gae = np.zeros((T, N), np.float32), np.zeros(N, np.float32)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else B_v[t + 1]
            nonterm = 1.0 - B_d[t]
            delta = B_r[t] + cfg["gamma"] * (nv * nonterm + B_term_v[t]) - B_v[t]
            gae = delta + cfg["gamma"] * cfg["gae_lambda"] * nonterm * gae
            adv[t] = gae
        ret = adv + B_v

        f = lambda x: torch.as_tensor(x.reshape(T * N, *x.shape[2:]))
        o_b, a_b, lp_b, adv_b, ret_b = f(B_o), f(B_a), f(B_lp), f(adv), f(ret)
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(T * N)
            for s in range(0, T * N, cfg["minibatch"]):
                mb = perm[s:s + cfg["minibatch"]]
                d = ac.dist(o_b[mb])
                ratio = (d.log_prob(a_b[mb]) - lp_b[mb]).exp()
                A = adv_b[mb]
                A = (A - A.mean()) / (A.std() + 1e-8)
                pg = -torch.min(ratio * A, ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * A).mean()
                vl = 0.5 * (ac.v(o_b[mb]).squeeze(-1) - ret_b[mb]).pow(2).mean()
                loss = pg + cfg["vf_coef"] * vl - cfg["ent_coef"] * d.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), cfg["max_grad_norm"])
                opt.step()

        if step >= next_eval:
            next_eval += cfg["eval_every"]
            with torch.no_grad():
                rets, _ = rollout(eval_env, greedy, cfg["eval_episodes"], seed=50_000)
            s_ = summarize(rets)
            eval_log.append((step, s_["mean_return"], s_["std_return"], s_["success_rate"]))
            print(f"[ppo s{seed}] step {step} eval {s_['mean_return']:.1f} succ {s_['success_rate']:.2f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    with torch.no_grad():
        rets, lens = rollout(eval_env, greedy, 100, seed=100_000)
    final = summarize(rets)
    final["mean_length"] = float(lens.mean())
    final["train_time_s"] = time.time() - t0
    return dict(train=train_log, eval=eval_log, final=final, model=ac.state_dict(), cfg=cfg)
