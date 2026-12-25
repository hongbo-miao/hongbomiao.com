import re

COORDINATE_PATTERN = re.compile(r"\[\s*(\d+)\s*,\s*(\d+)\s*\]")
COORDINATE_RANGE = 1000


def parse_click(
    text: str,
    screen_width: int,
    screen_height: int,
) -> tuple[float, float] | None:
    """Turn the last [x, y] in the answer, on the model's 0 to 1000 scale, into screen pixels."""
    matches = COORDINATE_PATTERN.findall(text)
    if not matches:
        return None
    x, y = matches[-1]
    return (
        int(x) / COORDINATE_RANGE * screen_width,
        int(y) / COORDINATE_RANGE * screen_height,
    )
