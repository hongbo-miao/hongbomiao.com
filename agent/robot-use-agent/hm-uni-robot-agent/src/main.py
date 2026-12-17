import argparse
import logging
import time
from pathlib import Path

from shared.constants.scene import TASK
from shared.services.environment_server import get_task_dir, run_environment_server
from shared.services.scripted_policy import run_pick_and_place
from uni_robot_agent import Session, SessionConfig

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a scripted RGB-only pick-and-place policy through uni-robot-agent on a local MuJoCo simulator.",
    )
    parser.add_argument("--port", type=int, default=18780)
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    args = parser.parse_args()

    run_id = f"hm-{int(time.time())}"
    run_dir = args.output_dir.resolve() / run_id
    task_dir = get_task_dir(TASK)

    with run_environment_server(
        task_dir=task_dir,
        output_dir=run_dir / "environment",
        run_id=run_id,
        port=args.port,
        cameras=["front", "top"],
    ) as env_url:
        config = SessionConfig(
            integration="robouse",
            env_url=env_url,
            no_sam3=True,
            output_dir=run_dir / "agent",
        )
        with Session(config) as session:
            run_pick_and_place(session)
            result = session.finish()

    logger.info(f"task_success={result.task_success}")
    logger.info(f"session_dir={result.session_dir}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    main()
