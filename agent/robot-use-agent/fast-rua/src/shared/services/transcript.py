"""
One episode's conversation, shaped like Fast-RUA's.

Pictures are numbered (`[picture 3: look: wrist]`) and sent as JPEG at quality 90; tool-call
arguments stay a dict for Qwen's chat template.
"""

import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image
from shared.constants.python_tool import PYTHON_TOOL


def _jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


class Transcript:
    def __init__(self, system_prompt: str) -> None:
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
        ]
        self.jpegs: list[bytes] = []  # picture N is jpegs[N - 1]
        self._call_count = 0

    def new_call_id(self) -> str:
        self._call_count += 1
        return f"call_{self._call_count:04d}"

    # ---- building ----------------------------------------------------------------------------
    def add_user(
        self,
        text: str,
        pictures: list[tuple[str, Image.Image]] | None = None,
    ) -> None:
        if not pictures:
            self.messages.append({"role": "user", "content": text})
            return
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for caption, image in pictures:
            self.jpegs.append(_jpeg(image))
            number = len(self.jpegs)
            content.append({"type": "text", "text": f"[picture {number}: {caption}]"})
            content.append({"type": "image", "picture": number})
        self.messages.append({"role": "user", "content": content})

    def add_assistant(self, text: str | None, tool_calls: list[dict[str, Any]]) -> None:
        message: dict[str, Any] = {"role": "assistant", "content": text or ""}
        if tool_calls:
            message["tool_calls"] = tool_calls
        self.messages.append(message)

    def add_tool_result(self, call_id: str, text: str) -> None:
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": text})

    # ---- rendering for a model or a file ----
    def _render(
        self,
        image_part: Callable[[int], dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Copy the messages, replacing each picture part with image_part(number)."""
        messages = json.loads(json.dumps(self.messages))
        for message in messages:
            if isinstance(message["content"], list):
                message["content"] = [
                    image_part(part["picture"]) if part["type"] == "image" else part
                    for part in message["content"]
                ]
        return messages

    def for_mlx(self) -> tuple[list[dict[str, Any]], list[Image.Image]]:
        """Messages for a Hugging Face chat template, and the images in order."""
        images: list[Image.Image] = []

        def image_part(number: int) -> dict[str, Any]:
            images.append(Image.open(io.BytesIO(self.jpegs[number - 1])).convert("RGB"))
            return {"type": "image"}

        return self._render(image_part), images

    def save(self, run_dir: Path, success: bool) -> None:
        """Write pictures/, transcript.json and, on success, sft.jsonl."""
        (run_dir / "pictures").mkdir(parents=True, exist_ok=True)
        for number, data in enumerate(self.jpegs, start=1):
            (run_dir / "pictures" / f"{number}.jpg").write_bytes(data)
        messages = self._render(
            lambda number: {"type": "image", "image": f"pictures/{number}.jpg"},
        )
        (run_dir / "transcript.json").write_text(
            json.dumps(messages, indent=2, ensure_ascii=False) + "\n",
        )
        if success:
            # Fast-RUA's SFT layout: one row per decision, the conversation up to that tool call.
            with (run_dir / "sft.jsonl").open("w") as file:
                for index, message in enumerate(messages):
                    if message["role"] == "assistant" and message.get("tool_calls"):
                        history = messages[: index + 1]
                        images = [
                            part["image"]
                            for item in history
                            if isinstance(item["content"], list)
                            for part in item["content"]
                            if part["type"] == "image"
                        ]
                        row = {
                            "messages": history,
                            "tools": [PYTHON_TOOL],
                            "images": images,
                        }
                        file.write(json.dumps(row, ensure_ascii=False) + "\n")
