# rl-experiments

Three reinforcement learning experiments with [Gymnasium](https://gymnasium.farama.org/),
[Stable-Baselines3](https://stable-baselines3.readthedocs.io/), and
[imitation](https://imitation.readthedocs.io/):

1. **CartPoleLeftRight** — a custom CartPole environment with a left/right goal, trained with PPO.
2. **Atari PPO** — Breakout and BeamRider from pixels, with a learning-rate sweep on Breakout.
3. **HalfCheetah behaviour cloning** — imitation learning from expert MuJoCo trajectories.

The notebooks are the executed runs. GitHub often cannot render `.ipynb` files of this size, so the
same notebooks are also published as HTML on
[GitHub Pages](https://standal0n3max.github.io/rl-experiments/). Plots, GIFs, MP4s, logs, and final
weights live in [`results/`](results/).

## Gallery

| CartPoleLeftRight (`ppo_wide`) | Breakout baseline | BeamRider |
| --- | --- | --- |
| ![CartPoleLeftRight policy](results/cartpole_leftright/videos/leftright.gif) | ![Breakout PPO](results/atari_ppo/videos/breakout_baseline.gif) | ![BeamRider PPO](results/atari_ppo/videos/beamrider.gif) |

![HalfCheetah behaviour cloning](results/halfcheetah_bc/videos/halfcheetah_bc.gif)

MP4 recordings: [CartPole episode 0](results/cartpole_leftright/videos/leftright-episode-0.mp4),
[episode 1](results/cartpole_leftright/videos/leftright-episode-1.mp4),
[episode 2](results/cartpole_leftright/videos/leftright-episode-2.mp4),
[Breakout](results/atari_ppo/videos/breakout_baseline.mp4),
[BeamRider](results/atari_ppo/videos/beamrider.mp4),
[HalfCheetah](results/halfcheetah_bc/videos/halfcheetah_bc.mp4).

![CartPoleLeftRight training curves](results/cartpole_leftright/figures/reward_plot.png)

![Atari observation stack](results/atari_ppo/figures/observation_stack.png)

![Breakout learning-rate sweep](results/atari_ppo/figures/breakout_lr_sweep.png)

![Atari training curves](results/atari_ppo/figures/reward_plot.png)

![HalfCheetah BC loss](results/halfcheetah_bc/figures/bc_loss.png)

![HalfCheetah BC reward vs expert](results/halfcheetah_bc/figures/reward_plot.png)

## CartPoleLeftRight

A CartPole variant whose observation is 5-dimensional: the usual cart and pole state plus a goal
bit (`0` = left edge, `1` = right edge). Two reward functions are compared:

- `smooth` pays a dense signal for moving the cart toward the requested edge while keeping the pole up.
- `goal` pays almost nothing until the cart enters a 0.4-wide strip at the edge without dropping the pole.

Three PPO runs of 100,000 steps:

| Run | Reward | Network | Last-20 mean |
| --- | --- | --- | --- |
| `ppo_small` | `smooth` | shared `[20, 12]` | 70.42 |
| `ppo_wide` | `smooth` | separate `pi=[64, 64]`, `vf=[64, 64]` | **78.17** |
| `ppo_goal` | `goal` | same wide network | 17.65 |

The wide `smooth` policy reaches a last-20 mean of about 78. The sparse `goal` reward stays near 18
after the same budget: the agent rarely sees a non-zero return, so PPO has little gradient to follow.

- Notebook: [`notebooks/cartpole_leftright.ipynb`](notebooks/cartpole_leftright.ipynb)
  ([HTML](https://standal0n3max.github.io/rl-experiments/cartpole_leftright.html),
  [nbviewer](https://nbviewer.org/github/standal0n3max/rl-experiments/blob/main/notebooks/cartpole_leftright.ipynb))
- Results: [`results/cartpole_leftright/`](results/cartpole_leftright/)

## Atari PPO

PPO with `CnnPolicy` on [Arcade Learning Environment](https://github.com/Farama-Foundation/Arcade-Learning-Environment)
games. Observations are stacks of four 84×84 grayscale frames. Standard Atari wrappers apply
(`NoopResetEnv`, `MaxAndSkipEnv`, `EpisodicLifeEnv`, `FireResetEnv`, `WarpFrame`, `ClipRewardEnv`),
then `VecFrameStack(n_stack=4)` and reward-only `VecNormalize`.

Breakout baseline uses the RL Baselines3 Zoo starting hyperparameters and a learning rate that
decays linearly from `2.5e-4` to zero, for 3M steps. Mean reward over the last 50 episodes: **63.80**.

A learning-rate sweep then trains Breakout for 1.5M steps with a constant rate and every other
setting fixed:

| Run | Learning rate | Mean, last 50 | Max |
| --- | --- | --- | --- |
| `breakout_lr1e-4` | `1e-4` | 19.30 | 41 |
| `breakout_lr2.5e-4` | `2.5e-4` | 30.36 | 80 |
| `breakout_lr5e-4` | `5e-4` | **37.18** | **234** |

The best rate on this budget is `5e-4`. BeamRider is trained for 5M steps with that rate.
Mean reward over the last 50 episodes: **1908**.

- Notebook: [`notebooks/atari_ppo.ipynb`](notebooks/atari_ppo.ipynb)
  ([HTML](https://standal0n3max.github.io/rl-experiments/atari_ppo.html),
  [nbviewer](https://nbviewer.org/github/standal0n3max/rl-experiments/blob/main/notebooks/atari_ppo.ipynb))
- Results: [`results/atari_ppo/`](results/atari_ppo/)

## HalfCheetah behaviour cloning

Behaviour cloning on `HalfCheetah-v4` from the expert dataset
[NathanGavenski/HalfCheetah-v4](https://huggingface.co/datasets/NathanGavenski/HalfCheetah-v4)
(1000 episodes, TD3 expert). The policy is `ActorCriticPolicy` with `net_arch=[256, 256]`, trained
for 60 epochs.

| Policy | Mean episode reward |
| --- | --- |
| Random | −267 |
| Behaviour cloning | **9124 ± 331** |
| Expert (dataset) | 9810 |

The cloned policy recovers **93%** of the expert return.

- Notebook: [`notebooks/halfcheetah_bc.ipynb`](notebooks/halfcheetah_bc.ipynb)
  ([HTML](https://standal0n3max.github.io/rl-experiments/halfcheetah_bc.html),
  [nbviewer](https://nbviewer.org/github/standal0n3max/rl-experiments/blob/main/notebooks/halfcheetah_bc.ipynb))
- Results: [`results/halfcheetah_bc/`](results/halfcheetah_bc/)

## Logs

Monitor CSVs and TensorBoard events are under each experiment's `logs/` folder. Example:

```bash
tensorboard --logdir results/atari_ppo/logs/tb
```

## Layout

```text
rl-experiments/
├── README.md
├── LICENSE
├── notebooks/          # executed runs
├── results/            # figures, videos, logs, final weights
└── docs/               # HTML versions of the notebooks (GitHub Pages)
```

## Stack

- [Gymnasium](https://gymnasium.farama.org/)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [imitation](https://imitation.readthedocs.io/)
- [PyTorch](https://pytorch.org/)
