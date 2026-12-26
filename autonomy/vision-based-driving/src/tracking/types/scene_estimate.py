from dataclasses import dataclass

from tracking.types.lane_state import LaneState
from tracking.types.lead_vehicle import LeadVehicle


@dataclass(frozen=True)
class SceneEstimate:
    """What the car believes is around it. Planning and control see nothing else."""

    lane: LaneState
    lead_vehicle: LeadVehicle | None
