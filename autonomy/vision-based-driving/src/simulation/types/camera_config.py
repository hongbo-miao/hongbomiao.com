import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CameraConfig:
    """A forward-facing camera on the roof. Distances are in meters from the center of the car."""

    width_px: int = 320
    height_px: int = 160
    field_of_view_deg: float = 65.0
    forward_offset_m: float = 1.2
    mount_height_m: float = 1.5
    # The simulator measures the mount height from the car's origin, which is this far above the road
    origin_height_m: float = 0.54

    @property
    def height_above_road_m(self) -> float:
        return self.mount_height_m + self.origin_height_m

    @property
    def focal_length_px(self) -> float:
        return self.width_px / 2 / math.tan(math.radians(self.field_of_view_deg) / 2)
