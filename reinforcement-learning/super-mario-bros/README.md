# Super Mario Bros

## Core Idea

An agent learns to play level 1-1 of Super Mario Bros. from the screen alone. Nobody tells it what a pipe or a Goomba is. It only sees pixels, presses buttons, and gets a reward for moving right and a penalty for dying.

It learns with Proximal Policy Optimization ([PPO](https://arxiv.org/abs/1707.06347)), written in plain PyTorch. It runs on macOS (Apple silicon) and Linux.

```sh
just install-dependencies
just dev
```

`just dev` trains the agent, then plays 20 episodes. Results are saved in `output`:

- `mario.gif`: the best of the 20 episodes
- `learning-curve.png`: distance and clear rate during training
- `agent.pt`: the trained network

`just play` plays 5 more episodes with the saved agent, without training again. It also works while training is still running.

## Results

The trained agent clears the level in 94 of 100 attempts.

|                  | Untrained  | Trained      |
| ---------------- | ---------- | ------------ |
| Level cleared    | 0 of 100   | 94 of 100    |
| Average distance | 767 pixels | 3,080 pixels |

The flag is at about 3,160 pixels. During training:

| Step    | Average distance | Level cleared |
| ------- | ---------------- | ------------- |
| 20,480  | 839 pixels       | 0%            |
| 204,800 | 1,347 pixels     | 2%            |
| 409,600 | 1,897 pixels     | 12%           |
| 614,400 | 2,699 pixels     | 54%           |
| 819,200 | 2,998 pixels     | 86%           |
| 983,040 | 3,068 pixels     | 92%           |

Each row is the average of the last 50 attempts. The run took 2 hours on a 4-core Intel Xeon CPU at 2.10 GHz with 16 GB of memory and Ubuntu 24.04, and was stopped at 983,040 of 1,000,000 steps. The emulator always runs on the CPU, so more CPU cores help as well as a GPU.

## How It Works

### What the Agent Sees and Does

| Part       | Value                                                                                                                                                                                                       |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Input      | The last 4 screens, in gray, resized to $84 \times 84$. One screen can't show which way things move                                                                                                         |
| Actions    | 7 button combinations, such as right, or right + A (jump)                                                                                                                                                   |
| Frame skip | Each action is held for 4 frames, so the agent decides 15 times per second                                                                                                                                  |
| Reward     | New distance to the right, coins, points and the flag, minus time and dying. It is divided by 100, because with large rewards the critic's gradient drowned out the actor's and the agent stopped improving |

### The Network

One convolutional network reads the screens and feeds two heads (`ActorCriticNetwork`):

- **Actor**: the probability of each action, $\pi(a|s)$
- **Critic**: the reward it expects from here on, $V(s)$

### The Training Loop

1. **Play**: 8 games run in parallel for 256 steps each (`collect_rollout`)
2. **Judge**: compare what happened with what the critic expected (`calculate_advantages`)
3. **Learn**: make the better actions more likely (`update_network`)

### Advantage

The advantage $A_t$ says how much better an action was than expected. Generalized Advantage Estimation adds up the surprises $\delta$ that follow the action:

```math
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t), \quad
A_t = \delta_t + \gamma \lambda A_{t+1}.
```

### Why PPO

A plain [actor-critic](../actor-critic-algorithm) uses each piece of experience once, because one large update can ruin the policy. PPO reuses it for 4 epochs, and stays safe by limiting how far the policy can move. With the probability ratio $r_t = \pi_{\text{new}}(a_t|s_t) / \pi_{\text{old}}(a_t|s_t)$ and $\epsilon = 0.2$:

```math
L^{\text{clip}} = \mathbb{E}\left[\min\left(r_t A_t, \; \text{clip}(r_t, 1 - \epsilon, 1 + \epsilon) A_t\right)\right].
```

Once the ratio leaves the range $[0.8, 1.2]$ in the direction that the advantage favors, the gradient is zero and the push stops.

### Other Levels

Change `level` in `src/training/types/training_config.py`, for example to `1-2`. Each level needs its own training.

### Where to Start Reading

1. `src/environment/utils/create_environment.py`
2. `src/training/utils/train_agent.py`
3. `src/training/utils/collect_rollout.py`
4. `src/training/utils/calculate_advantages.py`
5. `src/training/utils/update_network.py`
