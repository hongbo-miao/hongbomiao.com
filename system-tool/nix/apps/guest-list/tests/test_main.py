from guest_list.main import build_guest_list


def test_build_guest_list() -> None:
    guests = build_guest_list(["Alice", "Bob"]).guests
    assert [guest.name for guest in guests] == ["Alice", "Bob"]
