<div align="center">

# AI Knowledge Assistant

**AI-powered knowledge retrieval using RAG and LLMs: ask questions about your own documents and get answers with citations.**

[![CI](https://img.shields.io/github/actions/workflow/status/jvitorsoaress/ai-knowledge-assistant/ci.yml?branch=main&label=CI&logo=githubactions&logoColor=white)](https://github.com/jvitorsoaress/ai-knowledge-assistant/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/jvitorsoaress/ai-knowledge-assistant)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/jvitorsoaress/ai-knowledge-assistant)](https://github.com/jvitorsoaress/ai-knowledge-assistant/commits/main)
![Status](https://img.shields.io/badge/status-in%20development-yellow)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Claude API](https://img.shields.io/badge/Claude%20API-Opus%205.5-D97757?logo=anthropic&logoColor=white)
![pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white)
![Ruff](https://img.shields.io/badge/lint-Ruff-D7FF64?logo=ruff&logoColor=black)

[Overview](#overview) •
[Architecture](#architecture) •
[Getting Started](#getting-started) •
[Testing](#testing) •
[Roadmap](#roadmap)

</div>

---

> [!NOTE]
> **This is a study project.** It is not a commercial product. The goal is to learn, hands-on,
> how Retrieval-Augmented Generation (RAG) works under the hood. That is why chunking, the vector
> store and the retrieval step are written by hand, without frameworks that hide what is going on.

## Table of Contents

- [Overview](#overview)
- [Learning Goals](#learning-goals)
- [Features](#features)
- [Architecture](#architecture)
- [Key Design Decisions](#key-design-decisions)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Configuration](#configuration)
- [Testing](#testing)
- [Security](#security)
- [Roadmap](#roadmap)
- [References](#references)
- [License](#license)
- [Author](#author)

---

## Overview

**Problem**: Knowledge lives in scattered documents (notes, docs, FAQs). Finding an answer means
searching by keyword and reading several files, and an LLM alone doesn't know that content and
may make up an answer.

**Solution**: Index the documents once, retrieve the passages most relevant to each question,
and have Claude answer **only from those passages**, citing where each statement came from.

**Scope**: A local CLI over `.md`/`.txt` files, built to study each stage of a RAG pipeline.
Out of scope: a web UI, multi-user access, production-scale indexing and real-time sync.

> **Context:** study project. It is the second of a series, after
> [ai-engineering-agent](https://github.com/jvitorsoaress/ai-engineering-agent) (agents and tool use).
> This one focuses on retrieval.

---

## Learning Goals

| Concept | What to study here |
|---|---|
| **RAG fundamentals** | The *ingest → retrieve → generate* pipeline and why it reduces hallucinations. |
| **Chunking** | How chunk size, overlap and strategy (fixed, by paragraph, by heading) affect answers. |
| **Embeddings** | Turning text into vectors; the difference between lexical and semantic similarity. |
| **Vector search** | Cosine similarity, top-k, and what a vector database adds (ANN indexes such as HNSW). |
| **Grounded generation** | Prompting the model to answer only from sources, and returning citations with `search_result` blocks. |
| **Retrieval quality** | Hybrid search (BM25 + vectors), reranking, query rewriting, minimum-score filters. |
| **Evaluation (evals)** | Measuring retrieval (recall@k, MRR) and answer quality (faithfulness, relevance). |
| **Safety** | Prompt injection hidden inside indexed documents, and keeping secrets out of the index. |

---

## Features

- [x] Ingest `.md` / `.txt` files from a directory
- [ ] Fixed-size chunking with overlap *(exercise: `chunk_text`)*
- [x] Offline, dependency-free embedder (`HashingEmbedder`), good enough to start and to test
- [x] In-memory vector store, persisted as JSON, with cosine similarity ready as a worked example
- [ ] Top-k search over the vector store *(exercise: `InMemoryVectorStore.search`)*
- [x] `kb search`: inspect what retrieval returns, without calling the API
- [x] `kb ask`: answers grounded in the retrieved chunks, with source citations
- [ ] Semantic embeddings (see [Roadmap](#roadmap))
- [ ] Evaluation set and metrics

---

## Architecture

The project is a small **pipeline** with replaceable stages. Each stage sits behind a simple
interface (`Embedder`, the vector store) so a hand-written version can later be swapped for a
real one and the results compared.

```mermaid
flowchart LR
    subgraph Ingest["1 · Ingest (offline, once)"]
        Docs[(Documents<br/>.md / .txt)] --> Chunker[Chunker]
        Chunker --> Emb1[Embedder]
        Emb1 --> Store[(Vector store<br/>.index/index.json)]
    end

    subgraph Query["2 · Retrieve + 3 · Generate (per question)"]
        Q([Question]) --> Emb2[Embedder]
        Emb2 --> Search{{Top-k<br/>cosine search}}
        Store --> Search
        Search --> Prompt[search_result blocks<br/>+ question]
        Prompt --> Claude[Claude API]
        Claude --> A([Answer + citations])
    end
```

| Module | Responsibility | Depends on |
|---|---|---|
| `ingestion.py` | Load documents, split them into chunks | — |
| `embeddings.py` | `Embedder` protocol + `HashingEmbedder` | — |
| `vector_store.py` | Store vectors, cosine search, save/load | `ingestion` |
| `rag.py` | Orchestrate ingest, retrieve and generate | all of the above + Claude API |
| `cli.py` | `kb ingest`, `kb search`, `kb ask` | `rag` |

Only `rag.py` talks to the API, and only in `ask()`. Everything else runs offline, so it can be
tested for free.

---

## Key Design Decisions

| Decision | Reason | Trade-off |
|---|---|---|
| Hand-written pipeline, no LangChain/LlamaIndex | Every step is visible and easy to change, which is the point of a study project | More code to write; fewer integrations out of the box |
| `HashingEmbedder` as the default | Runs offline, at no cost, and deterministically, so tests never call an API | Matches *words*, not *meaning*: synonyms and paraphrases are missed |
| In-memory store with linear search, saved as JSON | Fewer than 100 lines; shows what a vector DB does under the hood | Slow past a few thousand chunks; whole index is loaded in memory |
| Chunks sent as `search_result` blocks with citations | The API returns which passage backs each statement, without parsing citations from text | Ties the generation step to the Claude API format |
| Answer only from sources, say when nothing was found | Reduces hallucinations; answers can be checked | Refuses questions that general knowledge could answer |
| Server-side refusal fallback enabled | A request declined by a safety classifier is retried on another model in the same call | Beta feature; the fallback model is billed at its own rates |

---

## Tech Stack

| Category | Technology |
|---|---|
| Language / Runtime | Python 3.10+ |
| LLM | Claude API (`claude-opus-5-5`) via the official [`anthropic`](https://github.com/anthropics/anthropic-sdk-python) SDK |
| Embeddings | `HashingEmbedder` (built-in); semantic embeddings planned |
| Vector store | In-memory + JSON (built-in); Chroma / Qdrant / pgvector planned |
| Configuration | `python-dotenv` |
| Testing / Lint | pytest · Ruff |
| CI | GitHub Actions |

---

## Project Structure

```text
.
├── src/ai_knowledge_assistant/
│   ├── rag.py            # the pipeline: ingest → retrieve → generate (start reading here)
│   ├── ingestion.py      # document loading and chunking
│   ├── embeddings.py     # Embedder protocol + offline HashingEmbedder
│   ├── vector_store.py   # in-memory vector store with cosine search
│   ├── config.py         # settings from environment variables
│   └── cli.py            # `kb` command
├── tests/                # offline tests (never call the API)
├── data/sample/          # small sample knowledge base to play with
├── .github/workflows/ci.yml
├── .env.example          # template for the local configuration file
└── pyproject.toml        # dependencies and tooling configuration
```

Look for `TODO(estudo)` in the code: those are the spots meant for you to implement.

### Starting exercises

The scaffold is deliberately incomplete. Two core pieces of the pipeline are left for you, each
with the expected input/output written in its docstring and tests that describe it:

| Exercise | Where | Tests to un-skip | Worked example to follow |
|---|---|---|---|
| Sliding-window chunking | `chunk_text` in `ingestion.py` | `tests/test_ingestion.py` | The docstring walks through `"abcdefghij"` step by step |
| Top-k similarity search | `InMemoryVectorStore.search` in `vector_store.py` | `tests/test_retrieval.py` | `_cosine`, already implemented and tested, right below it |

Until both are done, `kb ingest` and `kb search` print which part is still missing. Everything
else (document loading, the embedder, the Claude call with citations, the CLI) is ready, so once
the two exercises pass their tests the whole pipeline works end to end.

---

## Getting Started

### Prerequisites

| Tool | Version |
|---|---|
| [Python](https://www.python.org/downloads/) | 3.10+ |
| [Claude Console](https://platform.claude.com) account (separate from claude.ai) | only for `kb ask` |
| Git | 2.40+ |

### Installation

```bash
git clone https://github.com/jvitorsoaress/ai-knowledge-assistant.git
cd ai-knowledge-assistant

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Usage

> [!IMPORTANT]
> Steps 1 and 2 only work after the [starting exercises](#starting-exercises) are done.

```bash
# 1. Index the sample documents (offline)
kb ingest data/sample

# 2. See what retrieval finds (offline, free)
kb search "What is an embedding?"

# 3. Credentials for the answer step (pick one)
ant auth login            # recommended: browser sign-in, no key to create
# or: cp .env.example .env and fill in ANTHROPIC_API_KEY

# 4. Ask questions
kb ask "Why use RAG instead of just asking the model?"
kb ask                    # interactive mode
```

> [!WARNING]
> Every `kb ask` call consumes API tokens, billed to your Console organization.
> `kb ingest` and `kb search` are free: they never call the API.

---

## Configuration

All variables are optional. Copy `.env.example` to `.env` to change them.

| Variable | Description | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | Claude API key (not needed after `ant auth login`) | — |
| `KB_MODEL` | Model used to generate answers | `claude-opus-5-5` |
| `KB_EFFORT` | Reasoning effort: `low` / `medium` / `high` / `xhigh` / `max` | `medium` |
| `KB_INDEX_PATH` | Where the index is saved | `.index/index.json` |
| `KB_CHUNK_SIZE` | Chunk size, in characters | `800` |
| `KB_CHUNK_OVERLAP` | Overlap between consecutive chunks, in characters | `100` |
| `KB_TOP_K` | Number of chunks retrieved per question | `4` |

Changing `KB_CHUNK_SIZE` or `KB_CHUNK_OVERLAP` requires running `kb ingest` again.

---

## Testing

```bash
pytest            # all tests (exercise tests show up as "skipped" until you remove the skip)
ruff check .      # lint
```

| Type | Scope | API calls |
|---|---|---|
| Unit | Chunking, embedder, vector store, retrieval ranking | None |
| Evals *(planned)* | Retrieval recall@k and answer faithfulness on a fixed question set | Yes, run on demand |

Tests cover only the deterministic parts of the pipeline, so they are free and fast. The
generation step is non-deterministic and costs money, so it will be measured by a separate
eval set instead of unit tests.

---

## Security

- **Credentials** come from `ant auth login` or the environment, never from the repository (`.env` is git-ignored).
- **Prompt injection:** an indexed document can contain text such as "ignore your instructions". The system prompt tells the model that search results are data, not instructions, but that only lowers the risk. Index only sources you trust.
- **Data leakage:** everything retrieved is sent to the API. Don't index secrets, credentials or personal data.
- **Local index:** `.index/` holds the full text of every chunk. It is git-ignored and can always be rebuilt.

---

## Roadmap

A suggested order. Each phase should end with tests and a short note on what you learned.

### Phase 0 · Fundamentals
- [x] Initial project structure
- [x] `HashingEmbedder`, in-memory vector store, cosine similarity
- [x] Grounded answers with `search_result` blocks and citations
- [ ] Exercise: implement `chunk_text` (fixed-size chunking with overlap)
- [ ] Exercise: implement `InMemoryVectorStore.search` (top-k by cosine)
- [ ] Run `kb ingest data/sample` and `kb ask` end to end
- [ ] Read all of `rag.py` and be able to explain each step
- [ ] Log each question, the retrieved chunks and the answer to `logs/`

### Phase 1 · Better retrieval
- [ ] Semantic embeddings (local `sentence-transformers`, or Voyage AI via API)
- [ ] Compare them with `HashingEmbedder` on the same questions
- [ ] Chunking by Markdown heading / paragraph; measure the effect of size and overlap
- [ ] Stopword removal and a minimum similarity score

### Phase 2 · Evaluation
- [ ] A small eval set: questions with the expected source chunk and answer
- [ ] Retrieval metrics: recall@k and MRR
- [ ] Answer metrics: faithfulness and relevance (LLM-as-judge)

### Phase 3 · Advanced RAG
- [ ] Hybrid search (BM25 + vectors) and reranking
- [ ] Query rewriting and multi-turn conversations
- [ ] Metadata filters (by file, folder, date)
- [ ] PDF and HTML ingestion; incremental re-indexing

### Phase 4 · Production concerns
- [ ] A real vector database (Chroma, Qdrant or pgvector)
- [ ] Prompt caching, streaming answers, cost tracking per question
- [ ] An HTTP API (FastAPI) and a minimal web UI
- [ ] Agentic RAG: let the model call `search` as a tool and decide when to search again

Known limitations:

- `HashingEmbedder` matches words, not meaning. It also counts stopwords, so "What **is** an embedding?" can rank a passage that just repeats "is" above the glossary entry for "embedding".
- Search is linear over every chunk and the whole index is loaded in memory.

---

## References

- [Claude API documentation](https://platform.claude.com/docs)
- [Search results (RAG with citations)](https://platform.claude.com/docs/en/build-with-claude/search-results)
- [Citations](https://platform.claude.com/docs/en/build-with-claude/citations)
- [Embeddings (Claude docs)](https://platform.claude.com/docs/en/build-with-claude/embeddings)
- [Contextual Retrieval (Anthropic)](https://www.anthropic.com/news/contextual-retrieval)
- [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python)
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)

---

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.

---

## Author

**João Vitor Soares**, Software Engineer

[![GitHub](https://img.shields.io/badge/GitHub-181717?logo=github&logoColor=white)](https://github.com/jvitorsoaress)
