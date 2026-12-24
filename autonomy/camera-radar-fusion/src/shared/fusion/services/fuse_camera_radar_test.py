from types import SimpleNamespace

import numpy as np
import torch
from shared.fusion.services.fuse_camera_radar import fuse_camera_radar


class TestFuseCameraRadar:
    def test_matches_radar_point_inside_bounding_box(self) -> None:
        box = SimpleNamespace(
            conf=torch.tensor([0.9]),
            xyxy=torch.tensor([[10.0, 10.0, 50.0, 50.0]]),
            cls=torch.tensor([2.0]),
        )

        class FakeYolo:
            names = {2: "car"}  # noqa: RUF012

            def __call__(
                self,
                _image: np.ndarray,
                verbose: bool,  # noqa: ARG002
            ) -> list[SimpleNamespace]:
                return [SimpleNamespace(boxes=[box])]

        fused_tracks, unmatched_camera, unmatched_radar = fuse_camera_radar(
            image=np.zeros((400, 400, 3), dtype=np.uint8),
            radar_points_3d=np.array([[3.0, 4.0, 0.0], [30.0, 40.0, 0.0]]),
            radar_velocities=np.array([5.0, 0.0]),
            radar_cross_sections=np.array([10.0, 10.0]),
            image_points=np.array([[30.0, 30.0], [390.0, 390.0]]),
            yolo_model=FakeYolo(),
        )

        assert [track.class_name for track in fused_tracks] == ["car"]
        assert fused_tracks[0].distance == 5.0
        assert fused_tracks[0].is_moving
        assert unmatched_camera == []
        assert len(unmatched_radar) == 1
