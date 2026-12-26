# One cell per reply: measure, grasp, place. Each carries a whole phase, like Fast-RUA's SFT data.
EXPERT_CELLS = [
    """cube = robot.measure('red cube'); print(cube)
plate = robot.measure('white plate'); print(plate)""",
    """yaw = cube.grip_yaw or 0
print(robot.goto((cube.center[0], cube.center[1], cube.top + 0.08), pitch=90, yaw=yaw, grip='open'))
cube = robot.measure(cube); print(cube)
m = robot.goto((cube.center[0], cube.center[1], cube.top - 0.015), yaw=cube.grip_yaw or yaw); print(m)
if m.ok:
    g = robot.gripper('close'); print(g)
    if g.holding:
        print(robot.goto(by=(0, 0, 0.10)))
robot.look('wrist')""",
    """px, py, _ = plate.center
print(robot.goto((px, py, 0.12)))
print(robot.goto((px, py, plate.top + 0.035), speed=0.1))
print(robot.gripper('open'))
print(robot.goto(by=(0, 0, 0.08)))
robot.look('agentview')""",
    "finish('stuck', 'The expert cells ran out before the task was done.')",
]
