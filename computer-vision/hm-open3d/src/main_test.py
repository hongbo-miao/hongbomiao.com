from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import main
import numpy as np
import open3d as o3d
import pytest


class TestMain:
    def test_removes_chair_from_point_cloud(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        points = np.random.default_rng(42).random((100, 3))
        point_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        point_cloud_path = str(tmp_path / "scene.ply")
        o3d.io.write_point_cloud(point_cloud_path, point_cloud)

        monkeypatch.setattr(
            o3d.data,
            "PLYPointCloud",
            lambda: SimpleNamespace(path=point_cloud_path),
        )
        monkeypatch.setattr(
            o3d.data,
            "DemoCropPointCloud",
            lambda: SimpleNamespace(cropped_json_path=""),
        )
        monkeypatch.setattr(
            o3d.visualization,
            "read_selection_polygon_volume",
            lambda _path: SimpleNamespace(
                crop_point_cloud=lambda pcd: pcd.select_by_index(list(range(20))),
            ),
        )
        draw_geometries = Mock()
        monkeypatch.setattr(o3d.visualization, "draw_geometries", draw_geometries)

        main.main()

        scene_without_chair, chair, *_ = draw_geometries.call_args.args[0]
        np.testing.assert_allclose(scene_without_chair.points, points[20:])
        np.testing.assert_allclose(chair.points, points[:20])
