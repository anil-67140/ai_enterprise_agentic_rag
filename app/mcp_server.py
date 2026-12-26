"""MCP tool so AI assistants can query your documents. The API must be running."""
import requests
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("local-rag")


@mcp.tool()
def ask_docs(question: str) -> str:
    """Answer a question from the indexed documents, with sources."""
    r = requests.post("http://localhost:8000/query", json={"q": question, "thread_id": "mcp"}, timeout=300)
    r.raise_for_status()
    data = r.json()
    return data["answer"] + "\nSources: " + ", ".join(sorted({d["source"] for d in data["sources"]}))


if __name__ == "__main__":
    mcp.run()
