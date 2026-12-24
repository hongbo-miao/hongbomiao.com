import socket
import struct

import main
import pytest


class TestSendCommand:
    def test_sends_dataref_packet(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with (
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver,
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender,
        ):
            receiver.bind(("127.0.0.1", 0))
            receiver.settimeout(5)
            monkeypatch.setattr(main, "X_PLANE_PORT", receiver.getsockname()[1])

            main.send_command(sender, "sim/flap_ratio", 0.25)
            packet = receiver.recv(1024)

        assert packet[:5] == b"DREF\0"
        assert struct.unpack("<f", packet[5:9])[0] == 0.25
        assert packet[9:].rstrip(b"\0") == b"sim/flap_ratio"
