# Fast-RUA

Run Fast-RUA's fine-tuned model ([Fast-RUA-4B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-4B-SFT)) on a Mac with [MLX](https://github.com/Blaizzy/mlx-vlm). It controls a robot in MuJoCo by writing Python to "put the red cube on the plate".

The model has one tool, `python(code)`, which runs a cell in a persistent session with a `robot` object that can look, find, measure and move. Nothing is scripted: the model reads the task and pictures, writes code, reads the robot's answers, and continues until the simulator reports success.

## How it works

The model gets Fast-RUA's LIBERO system prompt ([src/prompts/libero_concise_system.md](src/prompts/libero_concise_system.md)), copied unchanged from [Fast-RUA](https://github.com/roboterax/Fast-RUA/blob/bba5aa2b754c86c197594027b56680a32a670ad8/harness/prompts/libero_concise/system.md) (Apache-2.0), plus a task card and two start pictures. A typical first reply:

```python
red = robot.measure("red cube")
plate = robot.measure("plate")
print(red)
print(plate)
```

The robot answers in the format the model was trained on:

```text
Thing#1 'red cube'  center (0.461, -0.193, 0.021)  top 0.041  size 0.041×0.040×0.040 grip_yaw -62°  on z 0.001  2 views (agentview, wrist)
— step 0 of 300 · reply 1 of 30
```

Read the code in this order:

| File | What it does |
| --- | --- |
| [main.py](src/main.py) | Picks a policy and runs one episode |
| [services/run_episode.py](src/shared/services/run_episode.py) | The loop: ask the policy, run its cells, reply with the results |
| [services/mlx_policy.py](src/shared/services/mlx_policy.py) | Runs the model locally and parses its tool calls |
| [services/code_kernel.py](src/shared/services/code_kernel.py) | Runs cells, keeping variables between them |
| [services/robot.py](src/shared/services/robot.py) | The `robot` object: `goto`, `gripper`, `look`, `find`, `measure`, ... |
| [utils/find_masks.py](src/shared/utils/find_masks.py), [utils/measure_masks.py](src/shared/utils/measure_masks.py) | A color detector standing in for Fast-RUA's SAM3, and 3-D measuring from depth |
| [services/simulator.py](src/shared/services/simulator.py) | The MuJoCo tabletop and its success check |
| [services/transcript.py](src/shared/services/transcript.py) | The conversation, as sent to the model and saved |

The robot API leaves out some calls the prompt mentions (`arc`, `to_pixel`, `look(crop=)`, ...); the model gets a Python error if it uses one.

## Run

The first run downloads the model (about 10 GB). It needs an Apple silicon Mac with about 12 GB of free memory. `just dev-expert` runs three hand-written cells instead of the model, to check the simulator and robot.

Each run writes `output/<policy>-seed<seed>-<time>/` with `transcript.json`, `result.json`, the pictures, an `episode.gif` and, on success, Fast-RUA-style SFT rows in `sft.jsonl`.

## Results

On an M5 Pro (48 GB), seeds 0-10: 10 of 11 succeeded, in 73-108 of 300 steps and about 7 s per decision. Seed 3 fails: the cube slips out of the gripper and the model does not recover in 300 steps. The task is easy (a perfect depth camera and a color detector that never confuses objects), so read these numbers with care.
