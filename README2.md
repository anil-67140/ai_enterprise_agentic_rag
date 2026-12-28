# Local Agentic RAG

Ask questions about Kubernetes documents and get cited answers, on a CPU-only laptop, for free.

`question → condense (follow-ups) → hybrid search (dense + BM25, RRF) → rerank → answer with citations`
If nothing relevant is found, it rephrases once, then refuses.

| Part | Tool |
|---|---|
| LLM | Ollama `qwen3.5:2b` (or any OpenAI-compatible free tier) |
| Embeddings / reranker | FastEmbed, ONNX, CPU |
| Vector DB / memory | Embedded Qdrant / SQLite |
| Agent / API / UI | LangGraph / FastAPI / Streamlit |

## Run (Python 3.12, 8 GB RAM suggested)
1. Install [Ollama](https://ollama.com), then `ollama pull qwen3.5:2b`
2. `python -m venv .venv`, then activate (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` elsewhere)
3. `pip install -r requirements.txt`
4. Copy `.env.example` to `.env`
5. `python -m app.ingest` (first run downloads the small search models)
6. `uvicorn app.main:app`
7. In a second terminal: `streamlit run ui/app.py`

Stop the API before ingesting or evaluating: embedded Qdrant allows one process at a time.

## Evaluate
`python -m evals.run bm25 dense hybrid rerank` compares retrieval modes (hit@1, hit@5, MRR).

## MCP
`python -m app.mcp_server` exposes `ask_docs` to MCP clients while the API runs.

## Limits
Single user, small corpus, basic prompt-injection filter, no authentication. Do not expose it publicly as is.

## Credits
Rebuilt from [anil-67140/ai_enterprise_agentic_rag](https://github.com/anil-67140/ai_enterprise_agentic_rag).
