# mcp_faq_server.py
import os, sys, httpx
from mcp.server.fastmcp import FastMCP

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:10000")
mcp = FastMCP("faq-mcp")

@mcp.tool()
async def faq_search(query: str, k: int = 4) -> str:
    """Search FAQ RAG index and return top chunks."""
    async with httpx.AsyncClient(timeout=20) as c:
        r = await c.get(f"{BACKEND_URL}/faq_search", params={"q": query, "k": k})
        r.raise_for_status()
        data = r.json()
    hits = data.get("hits", [])
    if not hits:
        return "No matches."
    return "\n".join(f"- ({h.get('score'):.3f}) {h.get('text')}" for h in hits)

if __name__ == "__main__":
    print(f"Using BACKEND_URL: {BACKEND_URL}", file=sys.stderr)
    mcp.run()  # <-- correct


# # mcp_faq_server.py (FastMCP version)
# import os, httpx
# from mcp.server.fastmcp import FastMCP

# BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:10000")

# mcp = FastMCP("faq-mcp")

# @mcp.tool()
# async def faq_search(query: str, k: int = 4) -> str:
#     """Search FAQ RAG index and return top chunks."""
#     async with httpx.AsyncClient(timeout=20) as c:
#         r = await c.get(f"{BACKEND_URL}/faq_search", params={"q": query, "k": k})
#         r.raise_for_status()
#         data = r.json()
#     hits = data.get("hits", [])
#     if not hits:
#         return "No matches."
#     return "\n".join(f"- ({h.get('score'):.3f}) {h.get('text')}" for h in hits)

# if __name__ == "__main__":
#     mcp.run_stdio()

# import os, anyio, httpx
# from mcp.server import Server
# from mcp.server.stdio import stdio_server

# BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:10000")
# server = Server("faq-mcp")

# @server.tool("faq_search", description="Search FAQ RAG index and return top chunks")
# async def faq_search(query: str, k: int = 4) -> str:
#     async with httpx.AsyncClient(timeout=20) as c:
#         r = await c.get(f"{BACKEND_URL}/faq_search", params={"q": query, "k": k})
#         r.raise_for_status()
#         data = r.json()
#     hits = data.get("hits", [])
#     if not hits:
#         return "No matches."
#     lines = [f"- ({h.get('score'):.3f}) {h.get('text')}" for h in hits]
#     return "\n".join(lines)

# async def main():
#     async with stdio_server() as (r, w):
#         await server.run(r, w)

# if __name__ == "__main__":
#     anyio.run(main)
