import json
from pathlib import Path

from PIL import Image
from utils.get_sample_image_binary import get_sample_image_binary


class TestGetSampleImageBinary:
    def test_builds_triton_request(self, tmp_path: Path) -> None:
        image_path = tmp_path / "dog.jpg"
        Image.new("RGB", (32, 16)).save(image_path)

        body, header_length = get_sample_image_binary(image_path, "input", "output")

        header = json.loads(body[:header_length])
        assert header["inputs"][0]["name"] == "input"
        assert header["inputs"][0]["shape"] == [1, 3, 224, 224]
        assert len(body) - header_length == 3 * 224 * 224 * 4
