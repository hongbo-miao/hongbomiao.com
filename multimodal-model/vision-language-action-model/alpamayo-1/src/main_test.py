from pathlib import Path

import main
import pytest
import torch


class TestTrajectory:
    def test_scores_and_plots_trajectories(self, tmp_path: Path) -> None:
        ground_truth = torch.rand(1, 1, 8, 3)
        predicted = torch.stack([ground_truth + 1, ground_truth], dim=2)
        data = {"ego_future_xyz": ground_truth}
        output_path = tmp_path / "trajectory.png"

        main.visualize_trajectories(predicted, data, output_path)

        assert output_path.exists()
        assert main.calculate_min_ade(predicted, data) == pytest.approx(0)
