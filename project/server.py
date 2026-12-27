from mcp.server import MCPServer

mcp = MCPServer("Learning MCP")

@mcp.tool()
def add(a: int, b: int) -> int:
    """add 2 numbers."""
    return a + b;

if __name__ == "__main__":
    try:
        mcp.run()
    except:
        print("error starting the server")
    