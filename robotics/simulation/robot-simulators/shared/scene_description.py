"""Shapes of each body in scene.xml, in the body's frame."""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from benchmark import SCENE_XML


@dataclass(frozen=True)
class Shape:
    kind: str  # box, sphere or capsule
    position: tuple[float, float, float]
    rotation: tuple[float, float, float, float]  # (x, y, z, w)
    # box: half sizes; sphere: (radius,); capsule: (radius, length)
    size: tuple[float, ...]
    rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class Body:
    name: str
    shapes: tuple[Shape, ...]


def floats(text: str | None, default: tuple[float, ...] = ()) -> tuple[float, ...]:
    return tuple(map(float, text.split())) if text else default


def parse_geom(geom: ET.Element) -> Shape:
    kind = geom.get("type", "sphere")
    size = floats(geom.get("size"))
    position = floats(geom.get("pos"), (0.0, 0.0, 0.0))
    rotation = (0.0, 0.0, 0.0, 1.0)
    if kind == "capsule":
        # From fromto: start point, length, and the rotation taking +z onto the segment.
        x0, y0, z0, x1, y1, z1 = floats(geom.get("fromto"))
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        w = 1.0 + dz / length
        if w < 1e-9:
            rotation = (1.0, 0.0, 0.0, 0.0)
        else:
            norm = math.sqrt((dx / length) ** 2 + (dy / length) ** 2 + w * w)
            rotation = (-dy / length / norm, dx / length / norm, 0.0, w / norm)
        position, size = (x0, y0, z0), (size[0], length)
    return Shape(
        kind,
        position,
        rotation,
        size,
        floats(geom.get("rgba"), (0.5, 0.5, 0.5, 1.0)),
    )


def load_scene() -> tuple[Body, ...]:
    worldbody = ET.parse(SCENE_XML).getroot().find("worldbody")  # noqa: S314 - our own file
    return tuple(
        Body(body.get("name"), tuple(parse_geom(g) for g in body.findall("geom")))
        for body in worldbody.findall("body")
    )
