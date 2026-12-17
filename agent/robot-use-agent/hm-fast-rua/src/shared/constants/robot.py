MAX_SPEED_M_S = 0.25
# Fast-RUA's prompt: turning the hand 90 degrees costs about 45 steps.
MAX_YAW_RATE_DEG_S = 40.0
POSITION_TOLERANCE_M = 0.003
YAW_TOLERANCE_DEG = 2.0
MAX_SETTLE_STEPS = 20
HOLDING_MIN_GAP_M = 0.004
# Outlines in two cameras this close in 3-D are the same object.
SAME_OBJECT_DISTANCE_M = 0.04
# Re-measuring a Thing looks this far from where it was.
MOVED_OBJECT_DISTANCE_M = 0.08
# The hand trails its moving target by ~1.7 cm at full speed; more means it is pressing on something.
BLOCKED_LAG_M = 0.035
# Ending this far from the target after settling means something held the hand back.
PRESSING_ERROR_M = 0.005
LIFT_BEFORE_HOME_Z = 0.15
OUTLINE_COLOR = (255, 230, 0)
MARK_COLOR = (255, 0, 255)
