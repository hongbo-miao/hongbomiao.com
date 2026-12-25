import random

from PIL import Image, ImageDraw

SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720
CELL_SIZE = 80


class Board:
    """A pretend screen with one blue square, which moves to another cell after every click."""

    def __init__(self, seed: int) -> None:
        self._random = random.Random(seed)  # noqa: S311
        self.target = self._pick_cell()

    def _pick_cell(self) -> tuple[int, int]:
        return (
            self._random.randrange(SCREEN_WIDTH // CELL_SIZE),
            self._random.randrange(SCREEN_HEIGHT // CELL_SIZE),
        )

    def draw(self) -> Image.Image:
        column, row = self.target
        image = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), "white")
        draw = ImageDraw.Draw(image)
        for x in range(0, SCREEN_WIDTH, CELL_SIZE):
            draw.line((x, 0, x, SCREEN_HEIGHT), fill="lightgray")
        for y in range(0, SCREEN_HEIGHT, CELL_SIZE):
            draw.line((0, y, SCREEN_WIDTH, y), fill="lightgray")
        left, top = column * CELL_SIZE, row * CELL_SIZE
        draw.rectangle(
            (left, top, left + CELL_SIZE - 1, top + CELL_SIZE - 1),
            fill="blue",
        )
        return image

    def click(self, x: float, y: float) -> bool:
        is_hit = (int(x // CELL_SIZE), int(y // CELL_SIZE)) == self.target
        previous_target = self.target
        while self.target == previous_target:
            self.target = self._pick_cell()
        return is_hit
