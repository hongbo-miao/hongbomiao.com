import json
from pathlib import Path

import pytest
from shared.services.expert_policy import ExpertPolicy
from shared.services.run_episode import run_episode
from shared.services.simulator import Simulator


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_expert_solves_the_task(seed: int, tmp_path: Path) -> None:
    simulator = Simulator(seed=seed)
    result = run_episode(simulator, ExpertPolicy(), tmp_path)
    simulator.close()
    assert result["success"]
    assert result["end"] == "episode_over"
    assert result["steps_used"] < result["max_steps"]
    sft_rows = (tmp_path / "sft.jsonl").read_text().splitlines()
    assert len(sft_rows) == result["turns"]
    last_row = json.loads(sft_rows[-1])
    assert last_row["messages"][-1]["tool_calls"][0]["function"]["name"] == "python"
    assert last_row["images"][0].startswith("pictures/")
    transcript = json.loads((tmp_path / "transcript.json").read_text())
    assert transcript[-1]["content"].endswith(
        "The episode is over: the environment reports SUCCESS: the task is complete.",
    )
    assert (tmp_path / "episode.gif").is_file()
