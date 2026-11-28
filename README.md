# research-rag

Local retrieval over a personal research library (papers, slides, specs, Internet-Drafts).
Documents are parsed, chunked, embedded locally with Ollama, and searched with hybrid BM25 + vector
ranking. Claude Code reaches the index through an MCP server and cites every passage it uses.

## Prerequisites

- [uv](https://docs.astral.sh/uv/) and Python 3.12
- [Ollama](https://ollama.com) running locally, with the embedding model pulled:

```sh
ollama serve                      # if not already running
ollama pull embeddinggemma-2
uv sync
```

Environment overrides: `RESEARCH_RAG_HOME` (repo root; required when running outside it), `RESEARCH_RAG_OLLAMA_URL`
(default `http://localhost:11434`), `RESEARCH_RAG_MODEL` (default `embeddinggemma-2`).

## Library layout

Documents live under `library/`, in any folder structure you like (`papers/`, `specs/`,
`ietf-drafts/`, `own-work/`). They are listed in `library/manifest.json`, which records
each document's id, path, hash, title, `cite_as`, type and edition. `index/` is derived and gitignored.

Supported formats:

| Extension | Treated as |
|-----------|------------|
| `.pdf` | paper or PDF spec (parsed with Docling; scanned pages are OCRed) |
| `.html`, `.htm` | HTML spec |
| `.txt` | plain-text Internet-Draft |

Anything else is unsupported (`research-rag scan` lists it; `research-rag add` exits with code 2).

`library/.ragignore` (gitignore syntax) excludes files from `research-rag scan`, for example LaTeX sources
next to their compiled PDF, or non-research files.

## Commands

All commands run as `uv run research-rag <command>`.

Register files already placed under `library/` (add `--dry-run` to preview):

```sh
uv run research-rag scan
```

Copy a file or URL into `library/` and register it. A duplicate prints the existing id and changes nothing:

```sh
uv run research-rag add ~/Downloads/rfc9000.pdf --into specs --cite-as "RFC 9000" --title "QUIC: A UDP-Based Multiplexed and Secure Transport"
```

After `scan`, open `library/manifest.json` and set `title`, `cite_as` and `edition` for new entries.
Citations use `cite_as`, so it should name the edition (for example `ISO/IEC 23000-19:2024`,
`draft-ietf-moq-transport-23`, `Kara et al. 2026`).

Index new and changed documents (`--full` re-indexes everything, `--only ID` indexes one document).
A failing document is recorded with its error and never aborts the run; exit code 3 lists failures:

```sh
uv run research-rag index
uv run research-rag index --only draft-ietf-moq-transport-23
```

Show per-document status (id, type, status, chunk count, indexed at, note), followed by the time of the latest index write:

```sh
uv run research-rag status
```

Measure retrieval quality against `eval/questions.yaml` (doc recall and section recall at k):

```sh
uv run research-rag eval --k 8
```

If the embedding model, prefixes or chunker version change, the next `research-rag index` rebuilds the whole
index instead of mixing vectors.

## Register the MCP server with Claude Code

```sh
claude mcp add --scope user research-rag -e RESEARCH_RAG_HOME=/path/to/research-rag -- uv run --directory /path/to/research-rag research-rag-mcp
claude mcp list   # research-rag should show as connected
```

Tools exposed: `search` (hybrid, optional `doc_ids` and `doc_types` filters), `expand` (neighbouring
chunks of a hit) and `list_documents`.

## Citation format

Every hit carries a ready-made citation:

```
{cite_as}, §{section}, p. {page}            # papers, PDF specs, Internet-Drafts
{cite_as}, §{section}, {path}#{anchor}      # HTML specs
```

The section part falls back to the quoted last heading when a section number is not available, and
is omitted when there is neither. Pages use the printed page label when the PDF provides one.

## Evaluation questions

`eval/questions.yaml` holds the questions `research-rag eval` runs. Each entry:

```yaml
- q: "What does the EXT-X-TARGETDURATION tag specify in an HLS media playlist?"
  doc_id: draft-pantos-hls-rfc8216bis-22  # manifest id of the answering document
  section: "4.4.3"                        # quoted string, or null; prefix match (4.4 matches 4.4.3)
  source: user                         # seed = shipped with the repo, user = yours
```

Verify the expected location by reading the stored chunk before adding a question. Pass bars:
doc recall >= 0.95, section recall >= 0.80. Add your own questions with `source: user`; do not tune
the chunker toward them beyond one pass.
