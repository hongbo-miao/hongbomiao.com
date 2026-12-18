from pathlib import Path

import assets
import dagster as dg
import duckdb
import maintenance
import pytest
import store
from compute import JobRunner
from conftest import TOY_DRONE_ID, TOY_LEROBOT_ID
from experiments import DEFAULT_EXPERIMENTS_DIR, get_experiment, load_experiment
from fetchers import FETCHERS
from formats import READERS
from segmentation import METHODS

TABLE_ASSETS = [
    assets.raw_files,
    assets.canonical_tables,
    assets.derived_phases_and_events,
    assets.derived_stats,
    assets.derived_pairs,
    assets.derived_findings,
]
# Heavy assets run their job modules as local processes through Dagster Pipes
RESOURCES = {"compute": JobRunner()}
TABLE_SELECTION = [
    "raw/files",
    "canonical/experiments",
    "canonical/episodes",
    "canonical/frames",
    "canonical/video_refs",
    "canonical/signal_dictionary",
    "derived/phases",
    "derived/events",
    "derived/phase_stats",
    "derived/signal_stats",
    "derived/pairs",
]


def materialize(experiment_id: str) -> dg.ExecuteInProcessResult:
    return dg.materialize(
        TABLE_ASSETS,
        selection=TABLE_SELECTION,
        partition_key=experiment_id,
        resources=RESOURCES,
    )


@pytest.mark.usefixtures("experiment_store")
class TestPipeline:
    def test_lerobot_experiment(self) -> None:
        assert materialize(TOY_LEROBOT_ID).success

        episodes = store.read_table("canonical", "episodes").to_pylist()
        assert len(episodes) == 7
        holdout = [e["episode_id"] for e in episodes if e["split"] == "holdout"]
        assert holdout == [f"{TOY_LEROBOT_ID}/real/paraflex-seperate/ep_0001"]
        sim = next(e for e in episodes if e["domain"] == "sim")
        assert sim["variant"] == "cube"
        assert sim["task_family"] == "cube"
        assert sim["format"] == "lerobot_v3"

        frames = store.read_table("canonical", "frames")
        assert frames.num_rows == 7 * 240
        assert "cmd_gripper_open_pct" in frames.column_names

        references = store.read_table("canonical", "video_refs").to_pylist()
        assert len(references) == 14
        assert references[0]["uri"].endswith(
            "real/paraflex-seperate/videos/observation.images.front/chunk-000/file-000.mp4",
        )

        phases = store.read_table("derived", "phases").to_pylist()
        first = [
            p["phase"] for p in phases if p["episode_id"] == episodes[0]["episode_id"]
        ]
        assert first == ["rest", "reach", "grasp", "retract", "settle"]

        pairs = store.read_table("derived", "pairs").to_pylist()
        assert len(pairs) == 3 * 3
        top = next(
            p
            for p in pairs
            if p["real_episode_id"].endswith("ep_0000") and p["rank"] == 1
        )
        # The sim episode with the smallest joint offset is the closest
        assert top["sim_episode_id"] == (
            f"{TOY_LEROBOT_ID}/sim/paraflex_grab_cube_even4_setC_v3/ep_0000"
        )
        # Findings are shared by all experiments, so the table is not partitioned
        assert dg.materialize([assets.derived_findings]).success
        assert store.read_table("derived", "findings").num_rows == 0

    def test_drone_experiment(self) -> None:
        # Another platform category: no cameras, no gripper, threshold phases
        assert materialize(TOY_DRONE_ID).success
        episodes = store.read_table("canonical", "episodes").to_pylist()
        assert {e["platform_category"] for e in episodes} == {"drone"}
        assert {e["task"] for e in episodes} == {"Hover at 2 m and land"}
        assert len(store.read_table("canonical", "video_refs")) == 0

        phases = store.read_table("derived", "phases").to_pylist()
        first = [
            p["phase"]
            for p in sorted(phases, key=lambda p: p["phase_index"])
            if p["episode_id"] == f"{TOY_DRONE_ID}/real/field/ep_0000"
        ]
        assert first == ["ground", "airborne", "ground"]
        events = store.read_table("derived", "events").to_pylist()
        assert {e["event"] for e in events} == {"airborne_start", "ground_start"}
        assert len(store.read_table("derived", "pairs")) == 2 * 3

        # Dashboards read small aggregates instead of frames
        stats = store.read_table("derived", "phase_stats").to_pylist()
        airborne = next(
            s for s in stats if s["domain"] == "real" and s["phase"] == "airborne"
        )
        assert airborne["episodes"] == 2
        assert 0 < airborne["p50_s"] <= airborne["p90_s"] <= airborne["max_s"]
        signals = store.read_table("derived", "signal_stats").to_pylist()
        assert {(s["phase"], s["signal"]) for s in signals} >= {
            ("airborne", "altitude_m"),
            ("ground", "thrust_pct"),
        }
        ground = next(
            s
            for s in signals
            if (s["domain"], s["phase"], s["signal"])
            == ("real", "ground", "altitude_m")
        )
        assert ground["max"] <= 0.5

        # Lookup columns are indexed as tables are written
        indexes = {
            index.name
            for index in store.open_table("derived", "pairs").describe_indices()
        }
        assert {
            "experiment_id_idx",
            "real_episode_id_idx",
            "sim_episode_id_idx",
        } <= indexes

        dictionary = store.read_table("canonical", "signal_dictionary").to_pylist()
        assert {(r["column"], r["quantity"]) for r in dictionary} == {
            ("altitude_m", "position"),
            ("cmd_altitude_m", "position"),
            ("thrust_pct", "actuator"),
        }

    def test_experiments_share_tables_without_touching_each_other(self) -> None:
        assert materialize(TOY_LEROBOT_ID).success
        assert materialize(TOY_DRONE_ID).success
        # Rerunning one experiment replaces only its own rows
        assert materialize(TOY_DRONE_ID).success

        episodes = store.read_table("canonical", "episodes")
        counts = {
            experiment: episodes["experiment_id"].to_pylist().count(experiment)
            for experiment in (TOY_LEROBOT_ID, TOY_DRONE_ID)
        }
        assert counts == {TOY_LEROBOT_ID: 7, TOY_DRONE_ID: 5}

        # One frames table holds both platforms; a signal is null where a platform lacks it
        connection = duckdb.connect()
        connection.execute("LOAD lance")
        frames_uri = store.table_uri("canonical", "frames")
        sql = (
            "SELECT experiment_id, count(altitude_m), count(shoulder_lift_deg) "  # noqa: S608
            f"FROM '{frames_uri}' GROUP BY ALL ORDER BY ALL"
        )
        assert sorted(connection.execute(sql).fetchall()) == sorted(
            [(TOY_DRONE_ID, 5 * 150, 0), (TOY_LEROBOT_ID, 0, 7 * 240)],
        )
        experiments = store.read_table("canonical", "experiments").to_pylist()
        assert {e["experiment_id"]: e["name"] for e in experiments} == {
            TOY_DRONE_ID: "toy-drone",
            TOY_LEROBOT_ID: "toy-lerobot",
        }
        dictionary = store.read_table("canonical", "signal_dictionary").to_pylist()
        assert {(d["experiment_id"], d["column"]) for d in dictionary} >= {
            (TOY_DRONE_ID, "altitude_m"),
            (TOY_LEROBOT_ID, "cmd_gripper_open_pct"),
        }

    def test_checks_pass(self) -> None:
        materialize(TOY_LEROBOT_ID)
        result = dg.materialize(
            [
                *TABLE_ASSETS,
                assets.frames_time_increases,
                assets.every_episode_has_all_cameras,
                assets.phases_cover_episodes,
            ],
            selection=TABLE_SELECTION,
            partition_key=TOY_DRONE_ID,
            resources=RESOURCES,
        )
        checks = result.get_asset_check_evaluations()
        assert len(checks) == 3
        assert all(check.passed for check in checks)


class TestDescribeEpisode:
    def test_description_mentions_experiment_task_and_phases(self) -> None:
        text = assets.describe_episode(
            get_experiment(TOY_LEROBOT_ID),
            {
                "domain": "sim",
                "episode_index": 3,
                "dataset": "paraflex_grab_cube_even100_setC_v3",
                "task": "Grab the cube",
                "variant": "cube",
                "task_family": "cube",
                "split": "train",
                "length_frames": 240,
                "duration_s": 8.0,
            },
            [{"phase": "reach", "t0_s": 0.5, "t1_s": 3.0}],
            [
                {
                    "event": "grip_hold",
                    "value": 5.4,
                    "t_s": 4.0,
                    "description": "Gripper holds wider",
                },
            ],
        )
        assert "toy_arm arm simulated episode 3" in text
        assert "experiment toy-lerobot" in text
        assert "reach 0.5-3.0 s" in text
        assert "grip_hold, 5.4" in text


class TestRealExperimentConfigs:
    def test_every_config_loads_and_names_known_plugins(self) -> None:
        paths = sorted(Path(DEFAULT_EXPERIMENTS_DIR).glob("*.yaml"))
        assert paths
        for path in paths:
            experiment = load_experiment(path)
            assert experiment.segmentation.method in METHODS
            for source in experiment.sources:
                assert source.format in READERS
                assert source.fetch.kind in FETCHERS


@pytest.mark.usefixtures("experiment_store")
class TestMaintenance:
    def test_compacts_indexes_and_keeps_data(self) -> None:
        assert materialize(TOY_DRONE_ID).success
        # Rewrite twice so there are old versions and several fragments
        assert materialize(TOY_DRONE_ID).success
        before = store.read_table("canonical", "episodes").num_rows
        result = maintenance.store_maintenance.execute_in_process(
            run_config={
                "ops": {"maintain_store": {"config": {"keep_versions_days": 0}}},
            },
        )
        assert result.success
        assert store.read_table("canonical", "episodes").num_rows == before
        episodes = store.open_table("canonical", "episodes")
        assert len(episodes.versions()) == 1
