import sys

import pytest
from guest_list.main import build_guest_list


def test_build_guest_list() -> None:
    guests = build_guest_list(["Alice", "Bob"]).guests
    assert [guest.name for guest in guests] == ["Alice", "Bob"]


# Bazel runs this file as a script, so hand it to pytest.
if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
