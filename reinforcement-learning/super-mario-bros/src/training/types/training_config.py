from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    level: str = "1-1"
    seed: int = 42
    total_step_count: int = 1_000_000
    environment_count: int = 8
    rollout_step_count: int = 256
    epoch_count: int = 4
    minibatch_size: int = 256
    learning_rate: float = 2.5e-4
    discount_factor: float = 0.95  # $\gamma$
    gae_lambda: float = 0.95  # $\lambda$
    clip_range: float = 0.2  # $\epsilon$
    value_loss_coefficient: float = 0.5  # $c_v$
    entropy_coefficient: float = 0.01  # $c_e$
    max_gradient_norm: float = 0.5
