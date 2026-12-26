"""
The tabletop scene in Fast-RUA's arm frame: origin at the arm's base, x forward, y left, z up.

A floating gripper stands in for the Franka Panda, so the hand always points straight down.
"""

# One agent-visible step: LIBERO's 20 Hz control.
CONTROL_STEP_S = 0.05
PHYSICS_STEP_S = 0.002
PHYSICS_STEPS_PER_CONTROL_STEP = round(CONTROL_STEP_S / PHYSICS_STEP_S)

TABLE_CENTER_XY = (0.6, 0.0)
TABLE_HALF_SIZE_XY = (0.35, 0.4)
SPAWN_X = (0.45, 0.72)
SPAWN_Y = (-0.2, 0.2)

# A Panda reaches about 0.8 m from its shoulder when pointing down, and folds onto itself
# closer than 0.25 m to its base.
SHOULDER = (0.0, 0.0, 0.333)
MAX_REACH_M = 0.80
MIN_BASE_DISTANCE_M = 0.25
HAND_JOINT_RANGES = {"x": (0.0, 1.0), "y": (-0.6, 0.6), "z": (-0.05, 0.8)}
HOME_POSITION = (0.45, 0.0, 0.26)

# Per finger: the pads open to 8 cm, like the Panda.
MAX_FINGER_OPENING_M = 0.04
CUBE_HALF_SIZE_M = 0.02
PLATE_RADIUS_M = 0.07
PLATE_HALF_HEIGHT_M = 0.005

IMAGE_SIZE = 512
CAMERAS = ("agentview", "wrist")
ROBOT_BODIES = ("hand", "finger_left", "finger_right")
CUBE_COLORS = {
    "red": (0.85, 0.12, 0.12),
    "green": (0.15, 0.7, 0.2),
    "blue": (0.15, 0.3, 0.85),
}

INSTRUCTION = "put the red cube on the plate"
TARGET_OBJECT = "red_cube"
HAND_JOINTS = ("hand_x", "hand_y", "hand_z", "hand_yaw")
FINGER_JOINTS = ("finger_left", "finger_right")
