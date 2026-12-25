# Landing a Lunar Module with Reinforcement Learning

**CMP4501 Introduction to Artificial Intelligence, Fall 2026 · Course project · Environment: `LunarLander-v3` (Gymnasium)**

**Group members:** Ceren Kutluk, Umut Koç, Fatma Sıla Alp

We teach an agent to land a spacecraft softly between two flags. We start from the methods of the course (Q-learning, approximate Q-learning, DQN) and extend them with SARSA, eligibility traces, Double DQN and PPO. All agents are written from scratch (NumPy and PyTorch), trained with 5 random seeds each, and compared with a random agent and with Gymnasium's hand-written controller.

**Main results** (mean ± std over 5 seeds, 100 test episodes per seed):

- **PPO is the best agent:** average return 252.8 ± 9.2, success rate 98.4%.
- **Approximate Q-learning also solves the task:** 215.3 ± 6.3 (80.0%), using only a linear function of binary features.
- **A plain Q-table is not enough:** one-step tabular Q-learning reaches −45.0. Eligibility traces and longer training lift it to 122.9, and sharing knowledge between similar states lifts it above 200.

![Frames of a landing by the trained PPO agent](docs/figures/fig_env.png)

**Contents:** [1. Environment](#1-environment-and-problem) · [2. Method](#2-method) · [3. Reward](#3-reward-and-penalty-design) · [4. Exploration](#4-exploration) · [5. Experiments](#5-experiments-and-comparisons) · [6. Results](#6-results) · [7. Videos](#7-videos) · [8. How to run](#8-how-to-run)

---

## 1. Environment and problem

The lander starts at the top centre of the screen with a random push. The ground is random in every episode, except for a flat landing pad between two flags at position (0, 0).

**What the agent observes.** A vector of 8 numbers:

| Symbol | Meaning |
|---|---|
| $x, y$ | horizontal and vertical position relative to the pad |
| $\dot x, \dot y$ | horizontal and vertical velocity |
| $\theta, \omega$ | angle and angular velocity |
| $c_L, c_R$ | 1 if the left / right leg touches the ground, otherwise 0 |

**What it can do.** 4 discrete actions: do nothing, fire the left engine, fire the main engine, fire the right engine.

**Goal.** Come to rest on the pad, slowly and upright, using little fuel. An episode with a return of at least 200 counts as a success.

**When an episode ends.** The lander crashes, leaves the screen ($x$ beyond ±1) or comes to rest. After 1000 steps the episode is cut off.

**As an MDP.** The agent does not know the transition model $T$ or the reward function $R$, so it cannot use value iteration or policy iteration and has to learn from experience. It maximises the expected discounted return

```math
G_t = \sum_{k=0}^{\infty} \gamma^k \, r_{t+k+1}, \qquad 0 \le \gamma < 1 .
```

**Why it is hard.** The state is continuous, the large rewards (±100) come hundreds of steps after the decisions that cause them, and hovering near the pad is a tempting local optimum: it avoids the crash penalty but never earns the landing bonus.

---

## 2. Method

The methods build on each other. Each one fixes a weakness of the one before.

| Method | How it stores knowledge | What it adds | Code |
|---|---|---|---|
| Q-learning, SARSA | table | the basic TD updates | [`tabular.py`](lunarlander/tabular.py) |
| Q(λ), SARSA(λ) | table | eligibility traces: rewards travel back faster | [`tabular.py`](lunarlander/tabular.py) |
| Approximate Q(λ), SARSA(λ) | linear function of features | similar states share what they learn | [`approx.py`](lunarlander/approx.py) |
| DQN, Double DQN | neural network | learns from the raw state | [`dqn.py`](lunarlander/dqn.py) |
| PPO | policy network and value network | learns the policy directly | [`ppo.py`](lunarlander/ppo.py) |

### 2.1 Tabular Q-learning and SARSA

A table needs a finite number of states. We cut each of the 6 continuous variables into 6 equal bins and keep the 2 leg contacts, which gives $6^6 \cdot 2^2 = 186624$ states.

After each transition, **Q-learning** moves the old value towards a new sample:

```math
Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right]
```

**SARSA** uses the action $a'$ that the agent will really take next, instead of the best one:

```math
Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \, Q(s',a') - Q(s,a) \right]
```

Q-learning is *off-policy*: it learns the value of the greedy policy while it explores. SARSA is *on-policy*: it learns the value of the policy it follows, including its random actions. In all our methods the future term is dropped if $s'$ is terminal, but kept if the episode was only cut off by the time limit.

### 2.2 Eligibility traces: Q(λ) and SARSA(λ)

With one-step updates, the +100 of a landing moves back by only one state per visit. Traces send every TD error $\delta$ back to the recently visited state-action pairs. The current pair gets the trace $e(s,a) \leftarrow 1$, and then for all pairs $(x,b)$:

```math
Q(x,b) \leftarrow Q(x,b) + \alpha \, \delta \, e(x,b), \qquad e(x,b) \leftarrow \gamma \lambda \, e(x,b)
```

A pair visited $k$ steps ago therefore receives the fraction $(\gamma\lambda)^k$ of the error. With $\gamma = 0.99$ and $\lambda = 0.9$ this reaches about 20 steps back. In Q(λ) the traces are cleared after an exploratory action (Watkins's version).

### 2.3 Approximate Q-learning with tile coding

A table learns every cell separately. Approximate Q-learning writes $Q$ as a weighted sum of features, so similar states share weights:

```math
Q_w(s,a) = \sum_f w_{f,a} \, x_f(s), \qquad w_{f,a} \leftarrow w_{f,a} + \frac{\alpha}{T} \, \delta \, e_{f,a}
```

Our features are 0/1 and come from **tile coding**: $T = 8$ grids lie over the state space, each shifted a little. In every state exactly one tile per grid is active, so $Q_w(s,a)$ is the sum of 8 weights. Nearby states share most of their tiles, so learning in one state also improves its neighbours. The error $\delta$ and the traces are the same as above, for both Q-learning and SARSA.

### 2.4 DQN and Double DQN

DQN replaces the table by a neural network $Q_\theta$ (two hidden layers of 128 units) that reads the raw state. It minimises the Huber loss between $Q_\theta(s,a)$ and the target

```math
y = r + \gamma \max_{a'} Q_{\theta^-}(s',a')
```

Two additions keep the training stable. A **replay buffer** stores past transitions and samples random minibatches, so that consecutive samples are not all alike. A **target network** $\theta^-$, a copy of $\theta$ refreshed every 1000 steps, keeps the target from moving after every update.

The max tends to overestimate values. **Double DQN** chooses the action with one network and evaluates it with the other:

```math
y = r + \gamma \, Q_{\theta^-}\left(s', \arg\max_{a'} Q_\theta(s',a')\right)
```

### 2.5 PPO

PPO learns a policy $\pi_\theta(a|s)$ directly, together with a value function $V_\phi(s)$ that judges how good each state is. It collects experience with the current policy and estimates the **advantage** $\hat A_t$: how much better the action was than expected.

```math
\hat A_t = \sum_{l \ge 0} (\gamma\lambda)^l \, \delta_{t+l}, \qquad \delta_t = r_{t+1} + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)
```

It then makes good actions more likely, but limits how far the policy may move in one update. With the probability ratio $\rho_t = \pi_\theta(a_t|s_t) / \pi_{old}(a_t|s_t)$ it maximises

```math
L^{CLIP} = \mathbb{E}_t \left[ \min\left( \rho_t \hat A_t, \; \mathrm{clip}(\rho_t, 1-\epsilon_c, 1+\epsilon_c) \, \hat A_t \right) \right]
```

The full loss also trains $V_\phi$ and adds a small entropy bonus for exploration ([Section 4](#4-exploration)). The clip range is $\epsilon_c = 0.2$.

### 2.6 Hyperparameters

| | Q-learning, SARSA | Q(λ), SARSA(λ) | Approximate | DQN, Double DQN | PPO |
|---|---|---|---|---|---|
| Training steps | 3M | 10M | 6M | 300k | 1M |
| Learning rate | 0.1 | 0.05 | 0.1 (divided by 8 tilings) | 5e-4 (Adam) | 3e-4 (Adam) |
| Discount γ | 0.99 | 0.99 | 0.99 | 0.99 | 0.999 |
| λ | – | 0.9 | 0.9 | – | 0.98 |
| Batch | – | – | – | 64 from a buffer of 100k | 16 × 1024 steps, minibatch 64, 4 epochs |

These settings are the same for all seeds. The settings of the approximate agents were fixed in advance, without a search. The PPO settings are the published RL Baselines3 Zoo values; we switched to them after a first configuration failed on seeds 0 and 1. The DQN settings are common defaults.

---

## 3. Reward and penalty design

**The original reward.** All main experiments use the reward of the environment. With the potential

```math
\Phi_{env}(s) = -100\sqrt{x^2+y^2} - 100\sqrt{\dot x^2+\dot y^2} - 100|\theta| + 10\,c_L + 10\,c_R
```

each step gives

```math
r_{t+1} = \Phi_{env}(s_{t+1}) - \Phi_{env}(s_t) - 0.30\,[\text{main engine fires}] - 0.03\,[\text{side engine fires}]
```

At the end of an episode the step reward is replaced by **−100** for crashing or leaving the screen, or **+100** for coming to rest.

| Part | Type | Purpose |
|---|---|---|
| closer to the pad, slower, more upright | reward (penalty if the opposite) | guides the descent |
| +10 for each leg on the ground | reward | encourages touchdown |
| −0.30 main engine, −0.03 side engine, per step | penalty | saves fuel, discourages hovering |
| −100 crash or leaving the screen | penalty | safety |
| +100 at rest | reward | the actual goal |

**What we added.** In one experiment, Double DQN gets extra guidance towards the pad and an upright position:

```math
r' = r + \gamma \Phi(s') - \Phi(s), \qquad \Phi(s) = -0.5\sqrt{x^2+y^2} - 0.5|\theta|
```

**Why in this form.** A bonus such as "+1 when near the pad" could teach the agent to stay near the pad and collect it forever. Potential-based shaping does not change which policy is optimal (Ng et al., 1999), it only gives denser feedback.

**Effect.** The average return rose from 127.3 ± 80.0 to 183.8 ± 51.9 and the success rate from 33.8% to 61.0%. The gain is smaller than the spread between seeds, so it is promising but not conclusive. All returns in this README use the original reward, so the runs can be compared.

---

## 4. Exploration

**ε-greedy (all value-based agents).** With probability ε the agent takes a random action, otherwise the best known one. We start fully random and let ε decay:

```math
\varepsilon_k = \max\left(0.01, \; d^{\,k}\right)
```

| Agents | $k$ counts | $d$ | ε reaches 0.01 after |
|---|---|---|---|
| tabular and approximate | episodes | 0.9995 | about 9,200 episodes |
| DQN, Double DQN | steps | 0.99995 | about 92,000 steps |

Early in training the agent mostly explores and crashes a lot. As ε falls it uses what it has learned, and the small remaining ε keeps it trying alternatives. The approximate agents play 15,000–19,000 episodes, so in the second part of the training they act almost greedily.

**Does the speed of the decay matter?** We tested it with Double DQN:

| Decay | Average return | Success rate |
|---|---|---|
| main ($d$ = 0.99995) | 127.3 ± 80.0 | 33.8% |
| fast ($d$ = 0.9998, ε = 0.01 after 23,000 steps) | 180.4 ± 65.6 | 57.4% |
| slow ($d$ = 0.999995, ε is still 0.22 at the end) | 160.9 ± 80.1 | 57.8% |

![Double DQN with three speeds of ε decay](figures/curves_main_eps_fast_eps_slow_ddqn.png)

The differences are smaller than the spread between seeds, so we cannot name a best schedule.

**Exploration in PPO.** PPO has no ε. It samples actions from its own policy, which becomes more certain during training. An entropy bonus (coefficient 0.01) rewards it for not becoming certain too early. Without the bonus the result was the same (250.7 against 252.8), so sampling alone explores enough here.

During testing there is no exploration: every agent takes its best action.

---

## 5. Experiments and comparisons

**Protocol.** Every configuration is trained with seeds 0–4. During training the greedy policy is tested regularly on 20 episodes. At the end it is tested on 100 episodes, and all trained agents get the same 100 starting conditions. The shaded areas in the plots show ± one standard deviation over the seeds.

### 5.1 From a table to features

![Learning curves and final returns of the tabular and approximate agents](docs/figures/fig_tabular.png)

- **Traces and longer training help a lot.** Q-learning goes from −45.0 to 122.9 and SARSA from −52.8 to 119.9. The gain is visible early: after the same 3M steps, Q(λ) is at 109 and SARSA(λ) at 80 in the test during training, against −17 and −30 without traces. (The λ agents also use a smaller learning rate, so traces are not the only change.)
- **Sharing knowledge helps even more.** Tile coding lifts both methods above 200, in fewer steps than the λ table. The learning rule is the same, so the missing generalisation of the table was the main weakness.
- **Q-learning and SARSA perform alike.** Their differences are far smaller than the spread between seeds.

### 5.2 Deep reinforcement learning

![Learning curves and final returns of DQN, Double DQN and PPO](docs/figures/fig_main.png)

- **DQN and Double DQN learn faster at first but are unreliable.** Some seeds land well, others never learn to land.
- **PPO starts slowly but is stable.** All 5 seeds end above 200.
- **Double DQN is ahead of DQN** (127.3 against 80.8), but this is well within the spread, so we cannot say that it is better.

### 5.3 Changing one setting at a time

| Method | Change | Average return | Success rate |
|---|---|---|---|
| Double DQN | main setting | 127.3 ± 80.0 | 33.8% |
| | learning rate 1e-3 | 153.2 ± 80.7 | 47.8% |
| | learning rate 1e-4 | 74.4 ± 52.5 | 21.2% |
| | γ = 0.999 | −91.8 ± 80.8 | 4.6% |
| | extra reward shaping | 183.8 ± 51.9 | 61.0% |
| PPO | main setting (γ = 0.999, λ = 0.98) | 252.8 ± 9.2 | 98.4% |
| | γ = 0.99, λ = 0.95 | 102.0 ± 73.8 | 32.2% |
| | no entropy bonus | 250.7 ± 6.5 | 98.6% |
| Q-learning | 6 bins per variable (main setting) | −45.0 ± 24.8 | 6.4% |
| | 4 bins | −12.6 ± 28.7 | 10.6% |
| | 8 bins | −19.9 ± 46.7 | 14.2% |

**The discount factor matters most.** PPO needs the higher γ, while Double DQN fails with it. A landing takes about 330 steps. With γ = 0.99, a reward 300 steps away counts only $0.99^{300} \approx 0.05$; with γ = 0.999 it counts 0.74. This may explain why PPO benefits. For Double DQN, the larger targets may be harder to learn stably. We did not test these explanations.

<details>
<summary>Learning curves of these experiments</summary>

| | |
|---|---|
| ![Double DQN, learning rate](figures/curves_main_lr_1e-3_lr_1e-4_ddqn.png) | ![Double DQN, discount factor and shaping](figures/curves_main_gamma_0.999_shaped_ddqn.png) |
| ![PPO, discount factor and entropy bonus](figures/curves_main_ppo_gamma_0.99_ppo_ent_0_ppo.png) | ![Q-learning, number of bins](figures/curves_main_bins4_bins8_qlearning.png) |

</details>

---

## 6. Results

### Final scores

| Agent | Training steps | Average return | Success rate | Seeds that reached 200 | Training time per run |
|---|---|---|---|---|---|
| Random agent | – | −186.3 ± 9.2 | 0.0% | – | – |
| Q-learning | 3M | −45.0 ± 24.8 | 6.4 ± 3.7% | 0 / 5 | 3 min |
| SARSA | 3M | −52.8 ± 15.3 | 6.8 ± 3.8% | 0 / 5 | 3 min |
| Q(λ) | 10M | 122.9 ± 23.2 | 46.2 ± 9.0% | 2 / 5 | 20 min |
| SARSA(λ) | 10M | 119.9 ± 19.9 | 43.2 ± 6.4% | 4 / 5 | 19 min |
| Approximate Q(λ) | 6M | 215.3 ± 6.3 | 80.0 ± 2.4% | 5 / 5 | 12 min |
| Approximate SARSA(λ) | 6M | 216.4 ± 6.9 | 80.2 ± 4.5% | 5 / 5 | 11 min |
| DQN | 300k | 80.8 ± 104.8 | 32.0 ± 29.9% | 3 / 5 | 11 min |
| Double DQN | 300k | 127.3 ± 80.0 | 33.8 ± 32.5% | 4 / 5 | 11 min |
| **PPO** | 1M | **252.8 ± 9.2** | **98.4 ± 2.2%** | 5 / 5 | 13 min |
| Hand-written controller | – | 243.5 ± 9.9 | 92.0 ± 2.3% | – | – |

"Seeds that reached 200" counts runs whose 20-episode test average reached 200 at least once during training. The deep agents were trained on Google Colab and the others on a laptop, so training times are only a rough comparison.

### How the episodes end

Percent of the 500 final test episodes of each agent:

| Agent | On the pad | Beside the pad | Crashed | Left the screen | Time limit |
|---|---|---|---|---|---|
| Random agent | 0.0 | 0.0 | 92.0 | 8.0 | 0.0 |
| Q-learning | 5.0 | 7.8 | 68.6 | 9.0 | 9.6 |
| SARSA | 4.8 | 7.4 | 63.8 | 12.2 | 11.8 |
| Q(λ) | 34.2 | 21.6 | 34.0 | 2.4 | 7.8 |
| SARSA(λ) | 30.2 | 29.4 | 28.6 | 4.2 | 7.6 |
| Approximate Q(λ) | 48.2 | 39.2 | 7.8 | 0.8 | 4.0 |
| Approximate SARSA(λ) | 56.6 | 33.8 | 6.6 | 0.2 | 2.8 |
| DQN | 32.0 | 2.8 | 4.6 | 1.8 | 58.8 |
| Double DQN | 35.0 | 2.2 | 6.4 | 0.0 | 56.4 |
| **PPO** | **99.2** | 0.0 | 0.0 | 0.0 | 0.8 |
| Hand-written controller | 79.8 | 13.6 | 2.6 | 2.8 | 1.2 |

Each group fails in its own way:

- **One-step tabular agents crash.** Their view of speed and height is too coarse for a soft touchdown.
- **Approximate agents land safely, but often beside the pad.** A tile is almost as wide as the pad, so positions just inside and just outside the flags look similar.
- **DQN and Double DQN hover.** They have learned to avoid the crash penalty but not to finish the landing.
- **PPO lands on the pad** in 99.2% of the episodes, more often than the hand-written controller.

A soft landing beside the pad can still score above 200, so the success rate and the share of landings on the pad are not the same.

### Limitations

- The agents had different numbers of training steps. DQN was still improving at 300k steps, so the ranking holds for our budgets, not for the algorithms in general.
- The PPO settings were selected on seeds 0 and 1, which are also reported. This may favour PPO slightly.
- With 5 seeds, many of the differences in Section 5.3 are within the noise.
- We did not test wind or continuous actions.

---

## 7. Videos

The clips show **approximate Q-learning** (seed 0) at three stages of training. All three play the same test episode: same ground, same first push. We chose this episode because it shows the progress clearly.

| Early: 100k steps | Middle: 1M steps | Final: 6M steps |
|---|---|---|
| ![Early agent crashes](docs/videos/stage_early.gif) | ![Middle agent stays upright but crashes beside the pad](docs/videos/stage_middle.gif) | ![Final agent lands on the pad](docs/videos/stage_final.gif) |
| Return −297: crashes hard | Return −11: stays upright, but crashes beside the pad | Return 251: lands on the pad |
| [mp4](docs/videos/stage_early.mp4) | [mp4](docs/videos/stage_middle.mp4) | [mp4](docs/videos/stage_final.mp4) |

One episode can mislead, so we also tested every stage on 100 episodes:

| Training steps | ε | Average return | Success rate | On the pad | Beside the pad | Crashed |
|---|---|---|---|---|---|---|
| 100k (early) | 0.63 | −109.3 | 1% | 1% | 1% | 96% |
| 500k | 0.26 | −52.2 | 20% | 13% | 14% | 57% |
| 1M (middle) | 0.15 | 66.8 | 40% | 27% | 21% | 42% |
| 3M | 0.01 | 187.5 | 65% | 33% | 49% | 6% |
| 6M (final) | 0.01 | 208.0 | 78% | 51% | 36% | 9% |

The agent first learns not to crash, then to come to rest, and only later to do so on the pad. The remaining episodes left the screen or reached the time limit.

**Our best agent, PPO** (seed 0, after training), landing on the pad:

![PPO lands on the pad](docs/videos/ppo_landed.gif)

[mp4](docs/videos/ppo_landed.mp4)

More clips, including typical failures of each agent, are in [`docs/videos`](docs/videos).

---

## 8. How to run

### Install

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt      # if Box2D fails to build: pip install swig, then try again
```

### Train

```bash
python train.py --method ppo  --seed 0
python train.py --method dqn  --seed 0
python train.py --method ddqn --seed 0
python train.py --method qlearning --seed 0
python train.py --method sarsa     --seed 0
python train.py --method qlearning --seed 0 --tag lambda --set lam=0.9,alpha=0.05,total_steps=10000000
python train.py --method approxq   --seed 0 --tag approx --set total_steps=6000000
```

SARSA(λ) and approximate SARSA(λ) use the last two commands with `--method sarsa` and `--method approxsarsa`. The results of our runs are already in `results/`, so finished runs are skipped. Add `--force` to train again; this overwrites the stored result.

### Evaluate

```bash
python evaluate.py --method ppo --tag main --seed 0         # 100 greedy test episodes
python evaluate.py --method approxq --tag approx --seed 0
python -m lunarlander.baselines                             # random agent and hand-written controller
python failure_analysis.py                                  # how the episodes end
```

Physics can round differently on Windows and Linux, so scores may differ a little from the tables. The tabular and approximate agents were trained on Windows, the deep agents on Linux.

### Plots and videos

```bash
python analyze.py --tag main --methods dqn ddqn ppo         # learning curves and table -> figures/
python record.py --method ppo --seed 0 --episodes 3         # videos -> videos/
python train_stages.py                                      # approximate Q(λ), saved at several stages
python make_stage_videos.py                                 # early / middle / final videos
```

`bash run_all.sh 2` repeats all experiments with 2 parallel jobs. On Windows, `run_tabular.ps1` runs the tabular and approximate ones.

### Files

| Path | Content |
|---|---|
| `lunarlander/` | the algorithms, reward shaping and evaluation |
| `train.py`, `evaluate.py`, `record.py` | train, test and film an agent |
| `results/` | logs, scores and trained models |
| `figures/`, `docs/` | plots, tables, videos and project website |

---

## Division of work

| Member | Responsible for | Code | README sections |
|---|---|---|---|
| Fatma Sıla Alp | environment setup, baselines, tabular Q-learning and SARSA, eligibility traces, bin-size experiment | `common.py`, `baselines.py`, `tabular.py`, `train.py` | 1, 2.1, 2.2, 5.1 |
| Umut Koç | approximate Q-learning and SARSA with tile coding, DQN, Double DQN, exploration and reward-shaping experiments, training-stage videos | `approx.py`, `dqn.py`, `train_stages.py`, `make_stage_videos.py` | 2.3, 2.4, 3, 4, 7 |
| Ceren Kutluk | PPO and its experiments, evaluation, failure analysis, plots, project website | `ppo.py`, `evaluate.py`, `analyze.py`, `failure_analysis.py`, `record.py` | 2.5, 5.2, 5.3, 6, 8 |

## References

1. R. S. Sutton, A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018.
2. G. A. Rummery, M. Niranjan. On-line Q-learning using connectionist systems. Technical report, Cambridge University, 1994.
3. V. Mnih et al. Human-level control through deep reinforcement learning. *Nature*, 2015.
4. H. van Hasselt, A. Guez, D. Silver. Deep reinforcement learning with double Q-learning. *AAAI*, 2016.
5. J. Schulman et al. Proximal policy optimization algorithms. arXiv:1707.06347, 2017.
6. J. Schulman et al. High-dimensional continuous control using generalized advantage estimation. *ICLR*, 2016.
7. A. Y. Ng, D. Harada, S. Russell. Policy invariance under reward transformations. *ICML*, 1999.
8. M. Towers et al. Gymnasium: A standard interface for reinforcement learning environments. arXiv:2407.17032, 2024.
9. A. Raffin. RL Baselines3 Zoo. https://github.com/DLR-RM/rl-baselines3-zoo, 2020.

## Use of AI tools

We used Claude (Anthropic) for writing and debugging code, for the figures and for drafting this report.
