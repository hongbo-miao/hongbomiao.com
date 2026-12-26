import re


def is_right_answer(response: str, answer: float) -> bool:
    """Check the last number in the response."""
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", response)
    return bool(numbers) and abs(float(numbers[-1].replace(",", "")) - answer) < 0.006
