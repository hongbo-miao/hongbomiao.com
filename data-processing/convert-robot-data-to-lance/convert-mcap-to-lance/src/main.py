import argparse
import logging
from pathlib import Path

from conversion.utils.mcap_converter import McapConverter
from recording_lance import RecordingLanceWriter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert an MCAP file into Lance tables.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to an .mcap file.",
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
        "--timestamp-field",
        choices=["log_time", "publish_time"],
        default="log_time",
        help="Which MCAP message time becomes timestamp_ns.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with RecordingLanceWriter(args.output_dir) as writer:
        McapConverter(writer, timestamp_field=args.timestamp_field).convert(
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
