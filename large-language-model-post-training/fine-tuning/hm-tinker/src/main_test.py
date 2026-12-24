from types import SimpleNamespace

import main
from qwen3_renderer import Qwen3Renderer


class TestQwen3Renderer:
    def test_trains_only_on_assistant_response(self) -> None:
        tokenizer = SimpleNamespace(
            encode=lambda text, **_: [ord(character) for character in text],
        )
        messages = main.build_conversation_messages(
            user_message="Why is the sky blue?",
            assistant_response="<think>\nPirate speak.\n</think>\n\nAhoy!",
        )

        tokens, weights = Qwen3Renderer(tokenizer).build_supervised_example(messages)

        trained_text = "".join(chr(token) for token in tokens[weights == 1])
        assert trained_text == "Ahoy!<|im_end|>"
