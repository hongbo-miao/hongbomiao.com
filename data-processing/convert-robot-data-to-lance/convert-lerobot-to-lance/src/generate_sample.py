import logging
from pathlib import Path

from generation.utils.generate_lerobot_sample import write_sample_lerobot

logger = logging.getLogger(__name__)


def main() -> None:
    root = Path("data/sample-lerobot")
    write_sample_lerobot(root)
    logger.info(f"Wrote {root}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    main()
