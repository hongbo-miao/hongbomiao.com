from urllib.parse import parse_qs, urlsplit

import pytest
from review import ReviewPairConfig, recording_request_url


class TestRecordingRequestUrl:
    def test_sends_only_what_is_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RECORDING_SERVICE_URL", "http://recordings:8090/")
        url = recording_request_url(
            ReviewPairConfig(
                real_episode_id="x/real/a/ep_0001",
                signals=["altitude_m", "thrust_pct"],
            ),
        )
        parts = urlsplit(url)
        assert (
            f"{parts.scheme}://{parts.netloc}{parts.path}"
            == "http://recordings:8090/api/recordings"
        )
        assert parse_qs(parts.query) == {
            "real": ["x/real/a/ep_0001"],
            "signals": ["altitude_m,thrust_pct"],
        }

    def test_defaults_to_the_service_in_the_cluster(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("RECORDING_SERVICE_URL", raising=False)
        url = recording_request_url(ReviewPairConfig(experiment_id="lekiwi-paraflex"))
        assert (
            url
            == "http://recordings.rerun.svc.cluster.local:8090/api/recordings?experiment=lekiwi-paraflex"
        )
