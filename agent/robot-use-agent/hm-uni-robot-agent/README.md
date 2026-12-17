# uni-robot-agent

Runs a uni-robot-agent robot-use episode locally on macOS against the RoboUse MuJoCo tabletop simulator, with no GPU and no LLM.

`src/main.py` starts the RoboUse environment service for the `libero-style/libero-cube-on-plate` task, opens a `uni_robot_agent.Session` through the Python SDK, and runs a scripted policy ([src/shared/services/scripted_policy.py](src/shared/services/scripted_policy.py)) through the same robot tools an agent would use:

1. `capture_scene` takes calibrated RGB images from the `front` and `top` cameras (no depth, no privileged object poses)
2. Color segmentation finds the green cube in both views, and `locate` with `method=triangulate` returns its 3D position
3. The white plate is projected from the front view onto the table plane
4. `move`, `grasp`, `release` and `hold` perform the pick-and-place
5. `finish` ends the episode, and RoboUse's native physical grader decides `task_success`

## Usage

```shell
just dev
```

Each run writes to `output/<run-id>/`:

- `agent/`: harness `result.json`, `trajectory.jsonl` and tool images
- `environment/native/`: RoboUse verdict `result.json` and `recording.mp4`
