PYTHON_TOOL = {
    "type": "function",
    "function": {
        "name": "python",
        # Word for word Fast-RUA's runtime/episode.py.
        "description": (
            "Run Python code in your persistent session (`robot`, `np` and `math` are defined; "
            "variables stay between calls). Returns what the code printed, the value of a final "
            "expression, and any error. Pictures from robot.look() follow the result."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to run."},
            },
            "required": ["code"],
        },
    },
}
PICTURES_INTRO = "Camera observations:"
