from typing import Any

from uni_robot_agent import Session, ToolOutput


def call_tool(session: Session, name: str, arguments: dict[str, Any]) -> ToolOutput:
    """Call a uni-robot-agent tool and raise if it failed."""
    output = session.tools.call(name, arguments)
    if not output.success:
        message = f"{name} failed: {output.error}"
        raise RuntimeError(message)
    return output
