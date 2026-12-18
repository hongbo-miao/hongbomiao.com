import json
import os
import urllib.request
from urllib.parse import urlencode

import dagster as dg
from pydantic import Field

# The recording service builds and caches recordings; this job only asks it for one
DEFAULT_RECORDING_SERVICE_URL = "http://recordings.rerun.svc.cluster.local:8090"


class ReviewPairConfig(dg.Config):
    experiment_id: str = Field(
        default="",
        description="Experiment, by id or name, to pick the top pair from when no episodes are given",
    )
    real_episode_id: str = Field(
        default="",
        description="Real episode, e.g. <experiment id>/real/paraflex-seperate/ep_0025; empty picks the top pair",
    )
    sim_episode_id: str = Field(
        default="",
        description="Sim episode; empty picks the closest sim episode in derived/pairs",
    )
    signals: list[str] = Field(
        default=[],
        description="Signal columns to plot; empty uses the experiment's comparison signals",
    )


def recording_request_url(config: ReviewPairConfig) -> str:
    """Return the recording service URL that builds or reuses the recording this config asks for."""
    base = os.environ.get("RECORDING_SERVICE_URL", DEFAULT_RECORDING_SERVICE_URL)
    parameters = {
        "experiment": config.experiment_id,
        "real": config.real_episode_id,
        "sim": config.sim_episode_id,
        "signals": ",".join(config.signals),
    }
    query = urlencode({name: value for name, value in parameters.items() if value})
    return f"{base.rstrip('/')}/api/recordings?{query}"


@dg.op
def log_pair_to_rerun(context: dg.OpExecutionContext, config: ReviewPairConfig) -> None:
    """Ask the recording service for the recording of a real and sim episode pair and link it."""
    with urllib.request.urlopen(recording_request_url(config), timeout=300) as response:  # noqa: S310
        recording = json.load(response)
    context.log.info(f"Recording of {recording['episodes']}: {recording['viewer_url']}")


@dg.job(
    description="Ask the recording service for the Rerun recording of a real and sim pair",
)
def review_pair() -> None:
    log_pair_to_rerun()
