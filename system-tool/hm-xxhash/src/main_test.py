from pathlib import Path

import main
import xxhash


class TestGetFileXxh128:
    def test_hashes_whole_file(self, tmp_path: Path) -> None:
        content = b"hello" * 10_000
        file_path = tmp_path / "file.bin"
        file_path.write_bytes(content)

        assert main.get_file_xxh128(file_path) == xxhash.xxh128_hexdigest(content)
