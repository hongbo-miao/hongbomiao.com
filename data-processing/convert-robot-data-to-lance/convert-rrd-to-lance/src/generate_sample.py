import logging
from pathlib import Path

from generation.utils.generate_rrd_sample import write_sample_rrd

logger = logging.getLogger(__name__)


def main() -> None:
    path = Path("data/sample.rrd")
    write_sample_rrd(path)
    logger.info(f"Wrote {path}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    main()
