from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Learning MCP")

@mcp.tool()
def add(a: int, b: int) -> int:
    """add 2 numbers."""
    return a + b

if __name__ == "__main__":
    mcp.run(transport="stdio")
    