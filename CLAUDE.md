# research-rag

`research-rag` is a local RAG over a research document library (papers, specifications, IETF drafts). It indexes the documents under `library/` into a hybrid (vector + full-text) SQLite index, using embeddings from a local Ollama, and Claude Code queries it over MCP (`research-rag-mcp`). User-facing documentation is in `README.md`.

## Commands

- `uv run pytest` runs the tests (`-m "not slow"` skips the Docling model tests).
- `uv run research-rag scan [--dry-run]` registers new files under `library/`.
- `uv run research-rag add SOURCE` copies a file or URL into `library/` and registers it.
- `uv run research-rag index`, `uv run research-rag status`, `uv run research-rag eval`.
- `uv run research-rag meta [--apply] [--id ID] [--offline] [--title-search]` links documents to BibTeX entries.
- `uv run research-rag fetch [--key KEY] [--download]` downloads open-access copies of BibTeX works with no file.

## Code layout (`src/research_rag/`)

- `cli.py` (`research-rag`) and `server.py` (`research-rag-mcp`, stdio: nothing may print to stdout) are the entry points; `config.py` resolves paths and settings.
- `manifest.py` scans `library/` and keeps `manifest.json`; `indexer.py` runs manifest → parse → chunk → embed → store.
- Parsers: `parse_pdf.py` and `parse_html.py` (Docling, loaded lazily through `docling_converter.py`), `parse_ietf.py` (plain-text drafts). All emit the block model in `blocks.py`.
- `chunking.py` (section-aware chunks), `embed.py` (Ollama client), `store.py` (SQLite: documents, chunk vectors, FTS5).
- `search.py` (BM25 + vector, reciprocal rank fusion), `rerank.py` (optional cross-encoder), `citation.py`, `quote.py` (`verify_quote`).
- `bib.py` (BibTeX store), `meta.py` (`research-rag meta`), `fetch.py` (`research-rag fetch`), `evaluate.py` (`research-rag eval`).

## Constraints

### Runtime and configuration

- Python 3.12, managed with `uv`. Entry points: `research-rag = research_rag.cli:main`, `research-rag-mcp = research_rag.server:main`.
- Ollama at `http://localhost:11434` (env `RESEARCH_RAG_OLLAMA_URL`); model `embeddinggemma-2` (env `RESEARCH_RAG_MODEL`).
- All paths resolve from `RESEARCH_RAG_HOME` (absolute; defaults to the repo root only when running inside it). Never resolve from the current directory.
- Secrets and settings go in `$RESEARCH_RAG_HOME/.env` (gitignored; template `.env.example`, committed). Only the entry points load it (`config.load_env_file`); the real environment wins, blank values count as unset, and `RESEARCH_RAG_HOME` cannot be set there. Tests never read the real `.env` unless marked `real_env_file`.

### Embedding and chunking

- Vectors are 768-dim, and `dimensions: 768` is sent explicitly on every embed request. Vectors are L2-normalised before storage.
- Query prefix: `task: search result | query: {query}`. Document prefix: `title: {title} | text: {text}`, where `title` is the heading path joined with ` › `, or `none` when empty.
- One chunk per `/api/embed` request; `prompt_eval_count` is the chunk's token count (prefix included).
- Chunk target 400-600 tokens (estimate), hard cap 1,024 tokens including the prefix, measured by Ollama.
- Index metadata (model, model digest, dims, both prefixes, chunker version) mismatching the current config triggers a full re-index, never a mixed index.

### Library and manifest

- `index/` is derived and gitignored.
- Documents stay where the user puts them under `library/`. The manifest records each one's POSIX path relative to `library/`. `research-rag scan` registers new files; `library/.ragignore` (gitignore syntax) excludes files from scan.
- Supported formats: `.pdf`, `.html`/`.htm`, and `.txt` (treated as a plain-text Internet-Draft). Anything else is unsupported.
- Every edition is indexed. Search hides an entry whose `superseded_by` names an indexed document, unless `doc_ids` names it or `all_editions` is set. Citations use the manifest's `cite_as`, which includes the edition.
- A document that fails is recorded with `status='failed'` and an error string. It never aborts a run or disappears silently.

### BibTeX and network

- `library/references.bib` is primary; other `.bib` files under `library/` only add new works; `research-rag meta --apply` inserts new network entries into `references.bib` in key order. A manifest `bibkey` links a document to its entry.
- Only public identifiers go to Crossref/arXiv/datatracker unless `--title-search`; never title-search `own-work/` unless the entry is named with `--id`.
- `research-rag fetch` takes only legal open-access copies (arXiv, IETF, RFC Editor, OpenAlex `is_oa`); it never bypasses a paywall or a site that refuses scripts.

### Search

- Search returns at most `k=8` by default. RRF constant 60; each ranker contributes its top 50.
- A per-source cap (at most 2 hits per document in the top k) lowered retrieval quality (MRR 0.794 → 0.750, doc recall 1.000 → 0.867) and was dropped.
- Reranking is experimental and opt-in (`RESEARCH_RAG_RERANK=1`, `research-rag eval --rerank`): a sequence-classification cross-encoder reorders the top 15 fused hits at 512 tokens. It lowered MRR (0.794 → 0.724), so it stays off by default. With it off, torch is never imported.

