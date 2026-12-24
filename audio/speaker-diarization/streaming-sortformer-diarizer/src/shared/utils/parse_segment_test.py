from shared.utils.parse_segment import parse_segment


class TestParseSegment:
    def test_parses_times_and_speaker(self) -> None:
        assert parse_segment("0.08 2.56 speaker_1") == (0.08, 2.56, "speaker_1")
