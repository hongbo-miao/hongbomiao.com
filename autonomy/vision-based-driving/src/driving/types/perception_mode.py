from enum import StrEnum


class PerceptionMode(StrEnum):
    CAMERA = "camera"
    # The exact lane and traffic from the simulator. Shows the limit of the planning and control
    PERFECT = "perfect"
    # Assume a straight, empty road. Shows that the roads can't be driven without looking
    BLIND = "blind"
