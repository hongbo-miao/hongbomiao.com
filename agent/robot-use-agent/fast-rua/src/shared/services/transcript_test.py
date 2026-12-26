from PIL import Image
from shared.services.transcript import Transcript
from shared.utils.prompt import system_prompt


def test_fast_rua_prompt_with_placeholders_filled() -> None:
    text = system_prompt()
    assert text.startswith("# 1. Your job and the rules")
    assert "{{" not in text
    assert "Pictures are 512 x 512" in text


def test_numbers_pictures() -> None:
    transcript = Transcript("system")
    transcript.add_user(
        "card",
        [
            ("agentview at the start", Image.new("RGB", (8, 8))),
            ("wrist", Image.new("RGB", (8, 8))),
        ],
    )
    messages, images = transcript.for_mlx()
    assert len(images) == 2
    assert messages[1]["content"][1:3] == [
        {"type": "text", "text": "[picture 1: agentview at the start]"},
        {"type": "image"},
    ]


def test_mlx_form_keeps_dict_arguments() -> None:
    transcript = Transcript("system")
    call = {
        "id": "call_0001",
        "type": "function",
        "function": {"name": "python", "arguments": {"code": "x = 1"}},
    }
    transcript.add_assistant("", [call])
    assert transcript.for_mlx()[0][-1]["tool_calls"][0]["function"]["arguments"] == {
        "code": "x = 1",
    }
