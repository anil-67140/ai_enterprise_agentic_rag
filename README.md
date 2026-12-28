# Local Agentic RAG

[![CI](https://github.com/anil-67140/ai_enterprise_agentic_rag/actions/workflows/ci.yml/badge.svg)](https://github.com/anil-67140/ai_enterprise_agentic_rag/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

Ask questions about your technical documents (the sample set covers Kubernetes and Databricks jobs) and get answers with citations. It runs on a CPU-only laptop with a local model, with no paid API.

## Highlights

- **Hybrid retrieval:** dense vectors and BM25-style sparse vectors, fused with Reciprocal Rank Fusion (RRF)
- **Cross-encoder reranking:** 20 fused candidates are reranked and up to 4 are kept
- **Agentic flow (LangGraph):** rewrites follow-up questions, retries once when nothing relevant is found, then refuses
- **Cited answers:** the UI shows the source text behind each citation number
- **Conversation memory:** stored per chat thread in SQLite
- **Retrieval evaluation:** compares four search modes on a 15-question golden set, without an LLM
- **Interfaces:** FastAPI, Streamlit and an MCP tool
- **CI:** lint, unit tests and a BM25 retrieval evaluation on each push and pull request

## Architecture

```mermaid
flowchart LR
    U([User]) --> UI[Streamlit UI]
    MC([MCP client]) --> MCP[MCP server]
    UI -->|POST /query| API[FastAPI]
    MCP -->|POST /query| API
    API --> AG[LangGraph agent]
    AG <--> MEM[(SQLite<br/>chat memory)]
    AG --> RET[Hybrid search<br/>and reranker]
    RET <--> VDB[(Embedded Qdrant)]
    AG --> LLM[LLM<br/>Ollama or OpenAI-compatible API]
```

## How a question is answered

```mermaid
flowchart TD
    Q([Question]) --> C[Condense<br/>rewrite follow-ups as standalone queries]
    C --> R[Retrieve]
    R --> D{Relevant chunks<br/>found?}
    D -->|Yes| A[Answer with citations]
    D -->|No, first attempt| W[Rephrase the query]
    W --> R
    D -->|No, after retry| X[Refuse to answer]
    A --> E([Response])
    X --> E
```

The relevance cut-off (`min_rerank_score`) applies in the default `rerank` mode.

## Retrieval pipeline

```mermaid
flowchart TD
    subgraph Ingestion
        F[TXT, MD, HTML, PDF, DOCX, PPTX] --> CH[Chunk<br/>up to 1000 characters, with overlap]
        CH --> DE[Dense embeddings<br/>bge-small-en-v1.5]
        CH --> SP[Sparse term vectors]
        DE --> DB[(Qdrant)]
        SP --> DB
    end
    subgraph Search
        QQ([Query]) --> D1[Dense search<br/>top 20]
        QQ --> S1[Sparse search<br/>top 20]
        D1 --> RRF[RRF fusion<br/>top 20]
        S1 --> RRF
        RRF --> RR[Cross-encoder rerank]
        RR --> K[Score filter, up to 4 chunks]
    end
    DB -.-> D1
    DB -.-> S1
```

## Request sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant API as FastAPI
    participant Agent as LangGraph
    participant Store as Qdrant + reranker
    participant LLM
    User->>UI: Ask a question
    UI->>API: POST /query
    API->>API: Basic prompt-injection check
    API->>Agent: question + thread_id
    opt Follow-up question
        Agent->>LLM: Condense with chat history
        LLM-->>Agent: Standalone query
    end
    Agent->>Store: Search
    Store-->>Agent: Relevant chunks
    opt Nothing relevant
        Agent->>LLM: Rephrase query
        LLM-->>Agent: New query
        Agent->>Store: Search again
        Store-->>Agent: Chunks or nothing
    end
    alt Chunks found
        Agent->>LLM: Question + numbered context
        LLM-->>Agent: Cited answer
    else Still nothing
        Agent->>Agent: Use fixed refusal message
    end
    Agent-->>API: Answer, sources, steps
    API-->>UI: JSON response
    UI-->>User: Answer and sources
```

## Tech stack

| Part | Tool |
|---|---|
| LLM | Ollama `qwen3.5:2b`, or any OpenAI-compatible API |
| Embeddings and reranker | FastEmbed (ONNX, CPU) |
| Vector database | Embedded Qdrant |
| Chat memory | SQLite |
| Agent | LangGraph |
| API and UI | FastAPI, Streamlit |
| Tests and lint | pytest, Ruff, GitHub Actions |

## Quick start

Requires Python 3.12. 8 GB of RAM is suggested.

1. Install [Ollama](https://ollama.com), then run `ollama pull qwen3.5:2b`.
2. Clone and set up:

```bash
git clone https://github.com/anil-67140/ai_enterprise_agentic_rag.git
cd ai_enterprise_agentic_rag
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
python -m app.ingest             # first run downloads the search models
uvicorn app.main:app
```

3. In a second terminal, with the environment activated: `streamlit run ui/app.py`

## API

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"q": "What is the difference between HPA and VPA?", "thread_id": "demo"}'
```

The response holds `answer`, `sources`, `steps` and `seconds`. `GET /health` reports the status and model.

## MCP

With the API running, `python -m app.mcp_server` exposes an `ask_docs` tool to MCP clients.

## Evaluation

```bash
python -m evals.run bm25 dense hybrid rerank
```

Reports hit@1, hit@5 and MRR for each mode. A hit means the expected source file was retrieved; it does not measure answer quality. Stop the API first, because embedded Qdrant allows one process at a time.

## Project structure

```
app/
  main.py         FastAPI endpoints
  graph.py        LangGraph agent
  store.py        hybrid search and reranking
  ingest.py       document loading and chunking
  llm.py          LLM client
  config.py       settings
  mcp_server.py   MCP tool
ui/app.py         Streamlit chat
evals/            golden set and retrieval evaluation
tests/            unit tests
data/             sample documents
```

## Limitations

- Single user, small corpus; requests are processed one at a time
- No authentication, so do not expose it publicly as is
- The prompt-injection filter is a basic pattern match
- Ingestion rebuilds the whole index
- PPTX ingestion reads text boxes only

## Roadmap

- [ ] Answer-quality evaluation (faithfulness and relevance)
- [ ] Docker setup
- [ ] Incremental ingestion
- [ ] API authentication
