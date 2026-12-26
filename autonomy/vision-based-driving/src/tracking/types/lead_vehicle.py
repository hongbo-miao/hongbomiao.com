from dataclasses import dataclass


@dataclass(frozen=True)
class LeadVehicle:
    """The closest vehicle ahead in the same lane."""

    gap_m: float
    speed_mps: float
