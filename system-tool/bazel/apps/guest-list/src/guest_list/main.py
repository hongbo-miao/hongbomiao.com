import logging
import sys

from guest_schema import guest_capnp

logger = logging.getLogger(__name__)


def build_guest_list(names: list[str]) -> guest_capnp.GuestList:
    guest_list = guest_capnp.GuestList.new_message()
    guests = guest_list.init("guests", len(names))
    for guest, name in zip(guests, names, strict=True):
        guest.name = name
    return guest_list


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    # Usage: guest-list <name>... | guest-greeter
    names = sys.argv[1:]
    # The Cap'n Proto bytes go to stdout for the next program; logs go to stderr.
    sys.stdout.buffer.write(build_guest_list(names).to_bytes())
    logger.info(f"Wrote {len(names)} guests")


if __name__ == "__main__":
    main()
