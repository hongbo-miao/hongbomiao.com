import re
from typing import Any


def tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def parse_qwen_tool_calls(text: str) -> tuple[str, list[tuple[str, dict[str, str]]]]:
    """
    Split a Qwen reply into its text and its tool calls.

    Qwen writes calls as XML:
        <tool_call><function=python><parameter=code>...</parameter></function></tool_call>
    """
    answer = (
        text.rpartition("</think>")[2]
        .replace("<|im_end|>", "")
        .replace("<|endoftext|>", "")
    )
    call_pattern = r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>"
    parameter_pattern = r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>"
    calls = [
        (name, dict(re.findall(parameter_pattern, body, re.DOTALL)))
        for name, body in re.findall(call_pattern, answer, re.DOTALL)
    ]
    return answer.split("<tool_call>", 1)[0].strip(), calls
