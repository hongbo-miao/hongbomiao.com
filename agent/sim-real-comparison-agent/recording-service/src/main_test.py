from pathlib import Path

import lance
import pytest
import recordings
from conftest import CAR_ID, DRONE_ID, episode_id, experiment_rows, write_store
from main import app
from starlette.testclient import TestClient


@pytest.mark.usefixtures("store_root")
class TestResolveEpisodes:
    def test_experiment_name_gives_its_top_pair(self) -> None:
        assert recordings.resolve_episodes(experiment_id="toy-drone") == {
            "real": episode_id(DRONE_ID, "real", 0),
            "sim": episode_id(DRONE_ID, "sim", 0),
        }

    def test_sim_episode_is_shown_alone(self) -> None:
        sim = episode_id(CAR_ID, "sim", 0)
        assert recordings.resolve_episodes(sim_episode_id=sim) == {"sim": sim}

    def test_unknown_experiment(self) -> None:
        with pytest.raises(ValueError, match="Unknown experiment"):
            recordings.resolve_episodes(experiment_id="nope")


class TestRecordingKey:
    def test_depends_only_on_the_episodes_shown(self, store_root: Path) -> None:
        episodes = recordings.resolve_episodes(experiment_id="toy-drone")
        key = recordings.recording_key(episodes, ["altitude_m"])
        # Rewriting every table, other experiments included, keeps the key
        write_store(
            store_root,
            [
                experiment_rows(CAR_ID, "toy-car"),
                experiment_rows(DRONE_ID, "toy-drone"),
            ],
        )
        assert recordings.recording_key(episodes, ["altitude_m"]) == key
        # Changing this episode's rows gives a new key
        phases = lance.dataset(str(store_root / "derived" / "phases.lance"))
        phases.delete(f"episode_id = '{episodes['real']}' AND phase_index = 0")
        assert recordings.recording_key(episodes, ["altitude_m"]) != key


class TestService:
    def test_builds_caches_and_serves_a_recording(self, store_root: Path) -> None:
        client = TestClient(app)
        response = client.get("/api/recordings", params={"experiment": "toy-drone"})
        assert response.status_code == 200
        key = response.json()["key"]
        cached = store_root / "derived" / "recordings" / f"{key}.rrd"
        assert cached.exists()

        opened = client.get(
            "/open",
            params={"experiment": "toy-drone"},
            follow_redirects=False,
        )
        assert opened.status_code == 303
        assert key in opened.headers["location"]

        recording = client.get(f"/recordings/{key}.rrd")
        assert recording.status_code == 200
        assert recording.content == cached.read_bytes()
        assert recording.headers["access-control-allow-origin"] == "*"

    @pytest.mark.usefixtures("store_root")
    def test_unknown_inputs_are_not_found(self) -> None:
        client = TestClient(app)
        assert client.get("/open", params={"experiment": "nope"}).status_code == 404
        assert client.get(f"/recordings/{'0' * 32}.rrd").status_code == 404
        assert client.get("/recordings/not-a-key.rrd").status_code == 404
        assert client.get("/healthz").text == "ok"
