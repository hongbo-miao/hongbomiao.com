import main
import numpy as np


class TestLatticeBoltzmannSolver:
    def test_moving_lid_drags_fluid(self) -> None:
        solver = main.LatticeBoltzmannSolver(
            "Lid-driven Cavity Flow",
            16,
            16,
            0.0255,
            [0, 0, 0, 0],
            [[0.0, 0.0], [0.1, 0.0], [0.0, 0.0], [0.0, 0.0]],
        )
        solver.initialize_simulation_domain()
        for _ in range(10):
            solver.perform_collision_and_streaming()
            solver.update_macroscopic_variables()
            solver.apply_boundary_conditions()

        velocity = solver.velocity.to_numpy()

        assert np.isfinite(velocity).all()
        assert velocity[8, 14, 0] > velocity[8, 2, 0]
