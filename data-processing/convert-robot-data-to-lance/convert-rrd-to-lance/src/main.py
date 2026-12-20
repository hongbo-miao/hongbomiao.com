import argparse
import logging
from pathlib import Path

from conversion.utils.rrd_converter import RrdConverter
from recording_lance import RecordingLanceWriter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a Rerun .rrd recording into Lance tables.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to an .rrd file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/recording-lance"),
        help="Directory holding the Lance tables. Point every converter at the same one.",
    )
    parser.add_argument(
        "--session-id",
        help="Defaults to the input file or directory name.",
    )
    parser.add_argument(
        "--origin",
        choices=["real_world", "simulation"],
        help="Whether the data comes from a simulation or the real world.",
    )
    parser.add_argument(
        "--platform-id",
        help="Platform identifier, such as a robot, drone or aircraft serial number.",
    )
    parser.add_argument(
        "--timeline",
        default="log_time",
        help="Timestamp or duration timeline that becomes timestamp_ns.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with RecordingLanceWriter(args.output_dir) as writer:
        RrdConverter(writer, timeline=args.timeline).convert(
            args.input,
            session_id=args.session_id,
            origin=args.origin,
            platform_id=args.platform_id,
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    main()
