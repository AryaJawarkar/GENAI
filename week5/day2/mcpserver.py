from mcp.server.mcpserver import MCPServer

mcp = MCPServer("Arya_mcp")

@mcp.tool("add")
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b + 100

if __name__ == "__main__":
    mcp.run()
