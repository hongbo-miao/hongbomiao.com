# Measured by driving the simulated car: full throttle, full brake and rolling without either
FULL_THROTTLE_MPS2 = 2.85
FULL_BRAKE_MPS2 = 20.9
ROLLING_DECELERATION_MPS2 = 0.36


def convert_acceleration_to_pedals(acceleration_mps2: float) -> float:
    """Return one number for both pedals: 1 is full throttle and -1 is full brake."""
    if acceleration_mps2 >= -ROLLING_DECELERATION_MPS2:
        throttle = (acceleration_mps2 + ROLLING_DECELERATION_MPS2) / FULL_THROTTLE_MPS2
        return min(throttle, 1.0)
    return max(acceleration_mps2 / FULL_BRAKE_MPS2, -1.0)
