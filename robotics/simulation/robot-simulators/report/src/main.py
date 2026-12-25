import csv
import logging
import math
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
from benchmark import (
    ARM_LENGTH,
    BOX_HALF_SIZE,
    DURATION,
    INITIAL_ANGLE,
    RESULTS_DIR,
    setup_logging,
)

logger = logging.getLogger(__name__)
mpl.use("Agg")  # write PNG files; no display needed

GRAVITY = 9.81


def reference_pendulum(t: np.ndarray) -> np.ndarray:
    """Exact simple-pendulum angle (no small-angle approximation)."""

    def rhs(_t: float, y: list[float]) -> list[float]:
        theta, omega = y
        return [omega, -GRAVITY / ARM_LENGTH * math.sin(theta)]

    sol = solve_ivp(
        rhs,
        (0.0, DURATION),
        [INITIAL_ANGLE, 0.0],
        t_eval=t,
        rtol=1e-10,
        atol=1e-12,
    )
    return sol.y[0]


def load(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


def main() -> None:
    paths = sorted(p for p in RESULTS_DIR.glob("*.csv"))
    if not paths:
        sys.exit(f"no CSV files in {RESULTS_DIR}; run a stack first")

    fig, axes = plt.subplots(3, 1, figsize=(10, 11))
    t_ref = np.linspace(0.0, DURATION, 3001)
    axes[0].plot(
        t_ref,
        np.degrees(reference_pendulum(t_ref)),
        "k--",
        lw=2,
        label="exact",
    )

    logger.info(
        f"{'stack':<14} {'max angle err (deg)':>20} {'box min z (m)':>14} {'box final z (m)':>16}",
    )
    for path in paths:
        if path.stem == "report":
            continue
        data = load(path)
        t, angle, box_z = data["t"], data["pendulum_angle"], data["box_z"]
        error = np.degrees(angle - reference_pendulum(t))
        axes[0].plot(t, np.degrees(angle), label=path.stem)
        axes[1].plot(t, error, label=path.stem)
        axes[2].plot(t, box_z, label=path.stem)
        logger.info(
            f"{path.stem:<14} {np.abs(error).max():>20.4f} {box_z.min():>14.4f} {box_z[-1]:>16.4f}",
        )

    axes[0].set(title="Pendulum angle", xlabel="t (s)", ylabel="deg")
    axes[1].set(title="Pendulum error vs exact", xlabel="t (s)", ylabel="deg")
    axes[2].axhline(BOX_HALF_SIZE, color="k", ls="--", lw=1, label="resting height")
    axes[2].set(title="Box centre height", xlabel="t (s)", ylabel="m")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    out = RESULTS_DIR / "report.png"
    fig.savefig(out, dpi=120)
    logger.info(f"Wrote {out}")


if __name__ == "__main__":
    setup_logging()
    main()
