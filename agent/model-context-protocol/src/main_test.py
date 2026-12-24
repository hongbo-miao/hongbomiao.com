import asyncio

import main


class TestMain:
    def test_lists_tool(self) -> None:
        tools = asyncio.run(main.mcp.list_tools())

        assert [tool.name for tool in tools] == ["echo_tool"]

    def test_calls_tool(self) -> None:
        result = asyncio.run(main.mcp.call_tool("echo_tool", {"message": "hello"}))

        assert "Tool echo: hello" in str(result)

    def test_reads_resource(self) -> None:
        contents = asyncio.run(main.mcp.read_resource("echo://hello"))

        assert "Resource echo: hello" in str(list(contents))
