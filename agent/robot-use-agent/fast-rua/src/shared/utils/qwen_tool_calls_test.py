from shared.utils.qwen_tool_calls import parse_qwen_tool_calls


def test_xml_call_with_text_before_it() -> None:
    text = (
        "I'll measure both first.\n"
        "<tool_call>\n<function=python>\n<parameter=code>\nprint(robot.task)\n"
        "cube = robot.measure('red cube')\n</parameter>\n</function>\n</tool_call><|im_end|>"
    )
    assert parse_qwen_tool_calls(text) == (
        "I'll measure both first.",
        [("python", {"code": "print(robot.task)\ncube = robot.measure('red cube')"})],
    )


def test_thinking_is_dropped() -> None:
    text = "<think>\nplan\n</think>\n\n<tool_call>\n<function=python>\n<parameter=code>\nx = 1\n</parameter>\n</function>\n</tool_call>"
    assert parse_qwen_tool_calls(text) == ("", [("python", {"code": "x = 1"})])


def test_no_call() -> None:
    assert parse_qwen_tool_calls("The task is done.") == ("The task is done.", [])
