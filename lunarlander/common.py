"""Shared utilities: environment factory, reward shaping, seeding, evaluation."""
import random

import gymnasium as gym
import numpy as np
import torch

ENV_ID = "LunarLander-v3"
SOLVED = 200.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class RawRewardInfo(gym.Wrapper):
    """Stores the unmodified environment reward in info['raw_reward']."""

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        info["raw_reward"] = r
        return obs, r, term, trunc, info


class PotentialShaping(gym.Wrapper):
    """Potential-based reward shaping  F = gamma * Phi(s') - Phi(s)  (Ng et al., 1999).

    Phi(s) = -k_d * sqrt(x^2 + y^2) - k_a * |theta|
    Gymnasium's built-in reward already contains a similar potential term, so this
    is used in the ablation to test *extra* shaping (k_d, k_a > 0) against none.
    """

    def __init__(self, env, gamma=0.99, k_dist=0.0, k_angle=0.0):
        super().__init__(env)
        self.gamma, self.k_dist, self.k_angle = gamma, k_dist, k_angle
        self._phi = 0.0

    def _potential(self, obs):
        return -self.k_dist * float(np.hypot(obs[0], obs[1])) - self.k_angle * abs(float(obs[4]))

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self._phi = self._potential(obs)
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        phi = self._potential(obs)
        r = r + (0.0 if term else self.gamma * phi) - self._phi
        self._phi = phi
        return obs, r, term, trunc, info


def make_env(seed=None, shaping=None, gamma=0.99, render_mode=None, **kwargs):
    """shaping: None or dict(k_dist=..., k_angle=...). Extra kwargs go to gym.make
    (e.g. continuous=True, enable_wind=True)."""
    env = RawRewardInfo(gym.make(ENV_ID, render_mode=render_mode, **kwargs))
    if shaping:
        env = PotentialShaping(env, gamma=gamma, **shaping)
    return env


def rollout(env, policy, n_episodes=100, seed=10_000):
    """Run `policy(obs)->action` and return per-episode raw returns / lengths.
    Returns are the ORIGINAL environment reward (shaping removed) so that methods
    trained with different reward functions are comparable."""
    returns, lengths = [], []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done, ret, n = False, 0.0, 0
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            ret += info.get("raw_reward", r)
            n += 1
            done = term or trunc
        returns.append(ret)
        lengths.append(n)
    return np.array(returns), np.array(lengths)


def summarize(returns):
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "success_rate": float(np.mean(returns >= SOLVED)),
    }
