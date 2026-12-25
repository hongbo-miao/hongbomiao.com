LONG_ANSWER_INSTRUCTION = (
    "First describe the screen in one sentence. "
    "Then explain in one sentence what to do next. "
    'Then write the tool call as JSON: {"name": "computer", "arguments": {"action": "left_click", "coordinate": [x, y]}}'
)
SHORT_ANSWER_INSTRUCTION = (
    "Reply with only the coordinate to left_click, as [x, y], and nothing else."
)
