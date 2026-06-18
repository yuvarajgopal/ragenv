# Config RAG — Agentic RAG over `.properties` / `.vmargs` files

Ingest `key=value` configuration files, embed each entry, and ask natural-language
questions. An **agent** (Claude) decides when to search the vector store, can run
multiple searches, and answers grounded in the retrieved config — citing the file
and exact key/value.

The **vector backend is pluggable**: start with local **FAISS**, switch to
**Azure AI Search** later by changing a single value in `.env` — no code changes.

Put **each application in its own sub-folder** of `data/` — the folder name is
auto-attached to every chunk as the `app` tag, so apps with the same keys don't
collide and you can filter retrieval per app:

```
data/
  refdata-service/          <- app tag = "refdata-service"
    host.properties         refdata-service.REF-SERVER=srv01.com
    port.properties         refdata-service.REF-SERVER.https=7070
    memory.properties       refdata-service.REF-SERVER=-Xms16g
    common.vmargs           -Djava.io.tmpdir=/tmp
  pricing-service/          <- app tag = "pricing-service"
    host.properties         pricing-service.PRICE-SERVER=pricing01.com
    port.properties         pricing-service.PRICE-SERVER.https=9443
  ...                       (one folder per app; scales to dozens)
```

Files placed directly in `data/` (no sub-folder) are tagged `app="default"`.

## Architecture

```
files ─► parsing.py ─► embeddings.py ─► vectorstores/ ─┐
 (key=value)  (chunks)   (local | azure)  (faiss | azure)│  ingest.py
                                                         │
question ─► agent.py ──(search_config tool)──► retriever.py ─► vector store
                │
                └─► grounded answer with citations
```

Each line of config becomes one chunk. The embedded text is a natural-language
sentence (good for semantic search); the raw key/value/file is kept as metadata
(exact, traceable results).

## Setup

```bash
cd /Users/yuvarajgopal/code/rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then edit
```

Set `ANTHROPIC_API_KEY` in `.env` for the agentic `ask` / `chat` commands.
The default embeddings run locally (sentence-transformers) and need no key —
the first run downloads the model (~90 MB).

## Usage

```bash
python cli.py ingest                          # build the index from data/
python cli.py query --list-apps               # show app tags in the index
python cli.py query "https port" --app pricing-service   # retrieval, one app
python cli.py query "https port for REF-SERVER"          # retrieval, all apps
python cli.py ask   "what heap size does pricing-service use?"  # agentic answer
python cli.py chat                            # interactive
```

The agent is app-aware: ask "what's the https port for **pricing-service**?" and
it filters to that app automatically. The REST API takes an optional `"app"` field
on `/query` and exposes `GET /apps`.

Example:

```
$ python cli.py ask "what http and https ports does REF-SERVER use?"
REF-SERVER uses HTTP port 8080 and HTTPS port 7070
(from port.properties: refdata-service.REF-SERVER.http=8080,
 refdata-service.REF-SERVER.https=7070).
```

## Web UI

```bash
streamlit run app.py
```

Opens a chat at http://localhost:8501. Sidebar shows the active backends and lets
you:
- pick **Mode**: *Agent (LLM)* for grounded answers, or *Retrieval only* (no LLM
  key/quota needed — great for testing search),
- set **top_k**, and **Rebuild index** after changing files in `data/`.

Each answer shows an expandable **sources** panel with the exact file/key/value/score.

## REST API (remote access)

```bash
uvicorn api:app --host 0.0.0.0 --port 8000      # or: python api.py
```

Interactive docs (Swagger) at http://localhost:8000/docs.

| Method | Path      | Description                                   |
|--------|-----------|-----------------------------------------------|
| GET    | `/health` | active backends + index status                |
| POST   | `/query`  | raw semantic retrieval — **no LLM / no quota** |
| POST   | `/ask`    | agentic grounded answer + sources (uses LLM)  |
| POST   | `/ingest` | (re)build the index from `DATA_DIR`           |

Examples:

```bash
# retrieval only (works without any LLM key/quota)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"what https port does REF-SERVER use?","top_k":3}'

# agentic answer (needs LLM quota)
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"what http and https ports does REF-SERVER use?"}'
```

`/ask` returns `{"answer", "steps", "sources":[{file,key,value,score}]}`.
If the LLM is out of quota it returns HTTP 402 with a clear message (use `/query`).

> Exposing remotely: bind `0.0.0.0`, then put it behind a reverse proxy / auth
> (the API itself is unauthenticated). Don't expose it raw to the internet.

## Switching the vector backend

In `.env`:

```ini
VECTOR_BACKEND=faiss          # local, default
# VECTOR_BACKEND=azure_search # Azure AI Search (vector)
```

For Azure AI Search:

```bash
pip install azure-search-documents azure-core
```

```ini
VECTOR_BACKEND=azure_search
AZURE_SEARCH_ENDPOINT=https://<service>.search.windows.net
AZURE_SEARCH_API_KEY=<admin-key>
AZURE_SEARCH_INDEX=config-rag
```

Then re-run `python cli.py ingest`. The same flow works unchanged; the index is
created in the service automatically.

## Switching the LLM (agent)

Three things are independently pluggable: **vector backend**, **embeddings**, and
the **agent LLM**. To change the LLM, set `LLM_PROVIDER` in `.env`.

Anthropic (default, what you use now):

```ini
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
AGENT_MODEL=claude-sonnet-4-6
```

Any **OpenAI-compatible** endpoint (OpenAI, Azure OpenAI, **GitHub Models /
Copilot**, gateways) — `pip install openai`, then:

```ini
LLM_PROVIDER=openai
OPENAI_API_KEY=<key-or-token>
AGENT_MODEL=gpt-4o-mini
# OpenAI:        leave OPENAI_BASE_URL blank
# GitHub Models: OPENAI_BASE_URL=https://models.inference.ai.azure.com
# Azure OpenAI:  OPENAI_BASE_URL=https://<resource>.openai.azure.com/openai/v1/
OPENAI_BASE_URL=
```

No application code changes — `rag/agent.py` talks to a normalized interface;
`rag/llm.py` adapts each vendor's tool-calling format.

### Switching embeddings to Azure OpenAI

```ini
EMBEDDING_PROVIDER=azure_openai
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
AZURE_OPENAI_API_KEY=<key>
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small
```

(`pip install openai`)

## CI/CD ingestion

`python cli.py ingest` is a plain script — run it in any pipeline. A ready GitHub
Actions workflow is in `.github/workflows/ingest.yml` (triggers on changes under
`data/**`). Set backend choices as repo **Variables** and keys as repo **Secrets**.

Where the index ends up depends on the backend:

- **`VECTOR_BACKEND=azure_search` (recommended for CI/CD):** `ingest` pushes
  vectors into the managed service; your running app just queries it. No file
  handoff. The workflow needs `AZURE_SEARCH_*` (and embedding) secrets only.

- **`VECTOR_BACKEND=faiss`:** the index is local files (`index/`). CI is
  ephemeral, so the workflow **uploads `index/` as an artifact**. Your deploy must
  then fetch it (artifact download, blob storage, or bake into the app image) so
  the app loads the same index. The commented Azure Blob step shows one way.

Two rules: the **embedding provider/model must be identical at ingest and query**
(same vector dimensions), and **keys live in CI secrets**, never in the repo.

Alternative — trigger ingest on the live API instead of in CI: if the repo's
`data/` files are deployed alongside the running service, your pipeline can just
call `POST /ingest` after deploy (`curl -X POST https://host/ingest`).

## Adding / changing config

Drop more `.properties` or `.vmargs` files into `data/`, then re-run
`python cli.py ingest`. Filenames drive the category used to enrich embeddings
(`host`, `memory`, `port`, `common`, and `*.vmargs` are recognised).

## Extending to another backend

Implement `rag/vectorstores/base.py:VectorStore` and register it in
`rag/vectorstores/__init__.py:get_vector_store`. That's the only touch point.
```
