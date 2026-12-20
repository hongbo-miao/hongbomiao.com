import logging
from pathlib import Path

from generation.utils.generate_mcap_sample import write_sample_mcap

logger = logging.getLogger(__name__)


def main() -> None:
    path = Path("data/sample.mcap")
    write_sample_mcap(path)
    logger.info(f"Wrote {path}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    main()
