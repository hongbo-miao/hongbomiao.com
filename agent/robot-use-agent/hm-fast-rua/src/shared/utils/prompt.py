"""Fast-RUA's LIBERO system prompt with its placeholders filled, and the task card."""

from pathlib import Path

from shared.constants.world import HOME_POSITION, IMAGE_SIZE

PROMPT_PATH = Path(__file__).parents[2] / "prompts" / "libero_concise_system.md"
PLACEHOLDERS = {
    "{{agentview_description}}": (
        "faces the robot from across the table, about 1.1 m from the middle of the workspace and looking "
        "down at it: the robot's side is at the top of its picture, and the robot's left (+y) is on the "
        "picture's right"
    ),
    "{{gripper_name}}": "Panda",
    "{{initial_yaw}}": "0",
    "{{image_size}}": f"{IMAGE_SIZE} x {IMAGE_SIZE}",
}


def system_prompt() -> str:
    text = PROMPT_PATH.read_text()
    for placeholder, value in PLACEHOLDERS.items():
        text = text.replace(placeholder, value)
    return text.strip() + "\n"


def task_card(instruction: str, max_steps: int, max_turns: int) -> str:
    x, y, z = HOME_POSITION
    return (
        "# Task card\n\n"
        f"Instruction (from the benchmark; it is authoritative): '{instruction}'\n"
        "Task: red_cube_on_plate (hm-fast-rua MuJoCo tabletop, LIBERO style)\n"
        f"Step budget: {max_steps} steps ({max_steps * 0.05:.0f} s of simulated time) for the whole episode "
        "(used so far: 0). The episode ends by itself the moment the task is done.\n"
        "Start pose of the hand (robot.home() returns to it): "
        f"grasp point ({x:.3f}, {y:.3f}, {z:.3f}), pitch 90 yaw 0 roll 0, gripper opening 1.00.\n"
        "The arm frame has its origin at the arm's base plate, x forward (toward the workspace), y to the "
        "left, z up; the robot does not move.\n"
        "Pictures 1-2 below: agentview (across the workspace, facing the robot and looking down at the table "
        "in front of it); wrist (on the hand, looking where the fingers point), at the start; they stay in the "
        "conversation.\n\n"
        f"You have up to {max_turns} replies and 30 minutes for this episode; the simulation "
        "stands still while you think.\n"
    )
