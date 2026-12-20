import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# Fields that describe the message rather than carry measurements
SKIPPED_FIELDS = frozenset({"header", "stamp", "timestamp"})
NAME_FIELDS = ("name", "names", "joint_names")
COMPRESSED_VIDEO_FORMATS = frozenset({"h264", "h265", "hevc", "av1", "vp9"})


@dataclass(frozen=True)
class ImageMessage:
    data: bytes
    # "compressed" (JPEG/PNG), "video" (H.264/H.265/AV1/VP9 samples) or "raw"
    kind: str
    format: str
    width: int | None = None
    height: int | None = None
    step: int | None = None


def to_plain(value: Any) -> Any:  # noqa: ANN401, PLR0911
    """Turn a decoded ROS 2, protobuf or JSON message into dicts, lists and scalars."""
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, bytes | bytearray | memoryview):
        return bytes(value)
    if isinstance(value, Mapping):
        return {str(key): to_plain(item) for key, item in value.items()}
    if hasattr(value, "DESCRIPTOR") and hasattr(value, "HasField"):
        # Protobuf message. Fields without presence (proto3 scalars and repeated fields) are kept
        # even at their default, so a measurement of 0 is not lost.
        return {
            field.name: to_plain(getattr(value, field.name))
            for field in value.DESCRIPTOR.fields
            if not field.has_presence or value.HasField(field.name)
        }
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Sequence):
        return [to_plain(item) for item in value]
    slots = getattr(type(value), "__slots__", None)
    if slots:
        # ROS 2 message decoded by mcap-ros2-support
        return {slot: to_plain(getattr(value, slot)) for slot in slots}
    if hasattr(value, "__iter__"):
        # Protobuf repeated field containers
        return [to_plain(item) for item in value]
    return None


def _as_bytes(value: Any) -> bytes | None:  # noqa: ANN401
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        # JSON-encoded messages carry binary fields as base64
        try:
            return base64.b64decode(value, validate=True)
        except ValueError:
            return None
    if isinstance(value, list) and all(isinstance(item, int) for item in value):
        return bytes(value)
    return None


def find_image(message: Mapping[str, Any]) -> ImageMessage | None:
    """Detect ROS sensor_msgs and Foxglove image, compressed image and compressed video messages."""
    data = _as_bytes(message.get("data"))
    if data is None:
        return None
    image_format = message.get("format")
    if isinstance(image_format, str):
        normalized = image_format.lower()
        kind = "video" if normalized in COMPRESSED_VIDEO_FORMATS else "compressed"
        return ImageMessage(data=data, kind=kind, format=normalized)
    encoding = message.get("encoding")
    width = message.get("width")
    height = message.get("height")
    if isinstance(encoding, str) and isinstance(width, int) and isinstance(height, int):
        step = message.get("step")
        return ImageMessage(
            data=data,
            kind="raw",
            format=encoding,
            width=width,
            height=height,
            step=step if isinstance(step, int) and step > 0 else None,
        )
    return None


def _is_number(value: Any) -> bool:  # noqa: ANN401
    return isinstance(value, int | float) and not isinstance(value, str)


def _value_names(message: Mapping[str, Any]) -> list[str] | None:
    for field in NAME_FIELDS:
        names = message.get(field)
        if (
            isinstance(names, list)
            and names
            and all(isinstance(name, str) for name in names)
        ):
            return names
    return None


def flatten_numeric(
    message: Any,  # noqa: ANN401
    prefix: str = "",
) -> tuple[dict[str, list[float]], dict[str, list[str]]]:
    """
    Collect every numeric field of a plain message.

    Returns `{path: values}` and `{path: value_names}`. Arrays keep their elements together under one path,
    and sibling `name` lists (as in sensor_msgs/JointState) become the value names.
    """
    values: dict[str, list[float]] = {}
    names: dict[str, list[str]] = {}
    _flatten(message, prefix, values, names)
    return values, names


def _flatten(
    message: Any,  # noqa: ANN401
    prefix: str,
    values: dict[str, list[float]],
    names: dict[str, list[str]],
) -> None:
    if _is_number(message):
        values[prefix or "value"] = [float(message)]
        return
    if not isinstance(message, Mapping):
        return
    sibling_names = _value_names(message)
    for key, item in message.items():
        if key in SKIPPED_FIELDS:
            continue
        path = f"{prefix}/{key}" if prefix else key
        if isinstance(item, list):
            _flatten_list(item, path, sibling_names, values, names)
        elif _is_number(item) or isinstance(item, Mapping):
            _flatten(item, path, values, names)


def _flatten_list(
    items: list[Any],
    path: str,
    sibling_names: list[str] | None,
    values: dict[str, list[float]],
    names: dict[str, list[str]],
) -> None:
    if items and all(_is_number(item) for item in items):
        values[path] = [float(item) for item in items]
        if sibling_names is not None and len(sibling_names) == len(items):
            names[path] = sibling_names
        return
    for index, item in enumerate(items):
        if isinstance(item, Mapping):
            _flatten(item, f"{path}[{index}]", values, names)
