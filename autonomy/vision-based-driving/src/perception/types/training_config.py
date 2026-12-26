from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    epoch_count: int = 12
    batch_size: int = 16
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    # Background, road, lane line, vehicle. Lane lines and vehicles are rare but matter most
    class_weights: tuple[float, ...] = (1.0, 1.0, 3.0, 2.0)
