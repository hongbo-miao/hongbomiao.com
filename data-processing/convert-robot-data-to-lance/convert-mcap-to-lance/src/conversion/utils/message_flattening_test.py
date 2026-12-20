import base64

from conversion.utils.message_flattening import find_image, flatten_numeric, to_plain
from google.protobuf.wrappers_pb2 import DoubleValue


def test_flatten_nested_message() -> None:
    values, names = flatten_numeric(
        {
            "header": {"stamp": {"sec": 1}},
            "name": ["a", "b"],
            "position": [1, 2],
            "pose": {"position": {"x": 1.5}},
            "points": [{"x": 1}, {"x": 2}],
            "label": "text",
        },
    )
    assert values == {
        "position": [1.0, 2.0],
        "pose/position/x": [1.5],
        "points[0]/x": [1.0],
        "points[1]/x": [2.0],
    }
    assert names == {"position": ["a", "b"]}


def test_find_compressed_raw_and_video_images() -> None:
    compressed = find_image({"format": "jpeg", "data": b"\xff\xd8"})
    assert compressed is not None
    assert compressed.kind == "compressed"
    raw = find_image(
        {"encoding": "rgb8", "width": 2, "height": 1, "step": 6, "data": b"\x00" * 6},
    )
    assert raw is not None
    assert raw.kind == "raw"
    video = find_image(
        {"format": "h264", "data": base64.b64encode(b"\x00\x00\x01").decode()},
    )
    assert video is not None
    assert video.kind == "video"
    assert video.data == b"\x00\x00\x01"
    assert find_image({"position": [1.0]}) is None


def test_protobuf_zero_values_are_kept() -> None:
    # proto3 scalars equal to their default are not "set", but 0 is still a measurement
    assert to_plain(DoubleValue(value=0.0)) == {"value": 0.0}
