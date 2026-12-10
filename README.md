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

Keys and settings can live in `$RESEARCH_RAG_HOME/.env` instead of the shell (`cp .env.example .env`; `.env`
is gitignored). `research-rag` and `research-rag-mcp` read it at startup, from the research-rag home only, never from the
current directory. A variable already set in the environment wins, and a blank value counts as unset.
`RESEARCH_RAG_HOME` itself cannot be set there.

## Library layout

The public repository ships no documents: bring your own. They live under `$RESEARCH_RAG_HOME/library/`, in any
folder structure you like (`papers/`, `specs/`, `ietf-drafts/`). `library/manifest.json`, written by
`research-rag scan` and `research-rag add`, records each document's id, path, hash, title, `cite_as`, type and edition.
Keep `library/` under version control if you want it recoverable. `index/` is derived and gitignored.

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

Register files already placed under `library/` (add `--dry-run` to preview). A byte-identical copy of a
registered document is listed as `duplicate` and not registered; the file is left for you to delete:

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

When you add a newer edition of a document, set `superseded_by` on each older entry to the new entry's
id (for example `"superseded_by": "draft-ietf-moq-transport-23"` on `draft-ietf-moq-transport-22`).
Older editions stay indexed, but search hides them once the newer one is indexed. A search reaches them
when `doc_ids` names them, or with `all_editions`. `research-rag scan` and `research-rag status` print an `edition:`
line for a `superseded_by` that names a missing or unindexed document, and for a draft with more than
one edition that has no `superseded_by`.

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

Measure retrieval quality against `eval/questions.yaml` (doc and section recall at k, MRR,
recall@1/3, search latency):

```sh
uv run research-rag eval --k 8
uv run research-rag eval --questions eval/extra.yaml   # harder draft questions, awaiting review
uv run research-rag eval --rerank                           # same, with the experimental reranker
```

`--follow B` copies the MCP client's protocol: after the first search it runs up to B searches filtered to
one document each (`--follow-k`, default 5), on the documents of the first search's hits. Recall and groups
are scored on all the hits, while rank, MRR and latency come from the first search.

`--follow-other M` takes the last M of those B documents from `other_sources` instead: the documents that
matched below the top k (`Searcher.search_with_sources`). The MCP server does not return `other_sources`,
because it failed its gate (G1, 2026-12-01: group recall 0.714 → 0.800, bar +0.10). The flag measures a
client that could see them. `group reach` is the share of groups whose document appears in the first
search's hits or `other_sources`.

`--fts-depth N` sets how many chunks the full-text ranker contributes to fusion (default 50, the same as
the vector ranker). It exists to tune that depth against the eval sets; the MCP server uses the default.

Reranking is experimental and off by default. `RESEARCH_RAG_RERANK=1` turns it on for the MCP server:
a local cross-encoder (`RESEARCH_RAG_RERANK_MODEL`, default `BAAI/bge-reranker-v2-m3`, 2.2 GB download
on first use) reorders the top 15 fused hits, reading the first 512 tokens of each. It must be a
sequence-classification model; anything else is refused. On an M1 Pro it adds about 1.5 s p50
per query (p95 up to 3.9 s), and it did not pass its quality gate: on the seed questions MRR fell from 0.794 to 0.724.
If it fails to load, search falls back to the fused order and says so in its `note`.

Link documents to BibTeX entries and fill `doi`, `authors`, `year` and `bibkey` in the manifest.
It prints proposals by default; `--apply` writes them:

```sh
uv run research-rag meta                    # dry run: .bib files first, then Crossref / arXiv / datatracker
uv run research-rag meta --apply            # write the verified proposals
uv run research-rag meta --id ID --apply    # also apply a proposal marked "review" for this document
uv run research-rag meta --offline          # use only the library's .bib files
uv run research-rag meta --title-search     # send titles to Crossref when no identifier is found
```

Only public identifiers (DOI, arXiv id, draft name) are sent by default. `--title-search` sends
titles, but never for documents under `own-work/` unless they are named with `--id`. Set
`RESEARCH_RAG_CROSSREF_MAILTO` (in `.env` or the environment) to join Crossref's polite pool. `meta` changes `title` and `cite_as` only
where they still hold the scan default, and lists the documents that will re-embed.

Fetch open-access copies of BibTeX works that have no file in the library. It prints a report by
default; `--download` saves each file, checks it, registers it and links its `bibkey`:

```sh
uv run research-rag fetch                   # dry run: what can be downloaded, what needs a manual download
uv run research-rag fetch --download        # download, then run `uv run research-rag index`
uv run research-rag fetch --key KEY --download
```

Sources are arXiv, the IETF archive, the RFC Editor and OpenAlex's open-access locations for a DOI.
Every open-access location is tried in turn until one gives the right file; a HAL record with no
PDF link is fetched from `<record>/document`.
OpenAlex allows casual use with no key; put a free key (openalex.org → Settings → API key) in
`.env` as `RESEARCH_RAG_OPENALEX_KEY` for 10× the daily budget. The key is sent only to OpenAlex.
A file is kept only if it is a real PDF (or plain-text draft) and its first page carries at least 80%
of the title's words. Paywalled works, and works whose every open-access copy fails, are
listed as `manual` with each link and why it failed. Websites, repositories and books are listed as `not-a-document`.

If the embedding model, prefixes or chunker version change, the next `research-rag index` rebuilds the whole
index instead of mixing vectors.

## Register the MCP server with Claude Code

```sh
claude mcp add --scope user research-rag -e RESEARCH_RAG_HOME=/path/to/research-rag -- uv run --directory /path/to/research-rag research-rag-mcp
claude mcp list   # research-rag should show as connected
```

Tools exposed: `search` (hybrid, optional `doc_ids` and `doc_types` filters; superseded editions are
hidden unless `doc_ids` names them or `all_editions` is true), `expand` (neighbouring chunks of a hit),
`list_documents` (with each document's `superseded_by`), `bibtex` (look up entries by key, DOI or title/author words,
including works that have no file in the library), and `verify_quote`. Search results carry each hit's
`bibkey` and one `bibtex` map with those entries.

`verify_quote(doc_id, quote)` checks that a quoted sentence appears in a document's indexed text and
returns the chunks that hold it. The comparison keeps only letters and digits, after NFKC normalisation,
so line breaks, hyphenation, quotation marks and ligatures do not matter, but a changed word or a changed
case (`MUST` against `must`) does. A quote can span two chunks. Quotes need at least 20 letters or digits.
When an Internet-Draft quote is not found, `other_editions` names the other editions of the same draft
that contain it. The check reads the index, not the source file, so clause and step numbers still come
from the source file.

## BibTeX

Every `.bib` file under `library/` is read on demand (no re-index needed after an edit):

- `library/references.bib` is primary. Keep it deduplicated: one entry per key, one key per work.
- Other `.bib` files (for example a thesis's references) only add works whose key, DOI and title are
  all new. Their other entries are skipped, so an old copy cannot revive a merged key.
- `research-rag meta --apply` inserts new entries from Crossref, arXiv and the IETF datatracker into
  `references.bib`, each at its place in key order (case-insensitive). The rest of the file stays
  byte-for-byte, and a key the file already has in any case is never added again.
- A document's manifest `bibkey` links it to its entry. `research-rag scan` ignores `.bib` files.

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

When the answer is in several places, give `expected` instead of `doc_id` and `section`. It is a list of
groups: every group is required, and any one place in a group satisfies it:

```yaml
- q: "How does content steering work in HLS and DASH?"
  expected:
    - [{doc_id: draft-pantos-hls-rfc8216bis-22, section: "7"}]
    - [{doc_id: draft-pantos-content-steering-05}]
    - [{doc_id: dash-content-steering, section: "5"}]
  source: user
```

`doc_id` plus `section` is shorthand for one group with one place.

`research-rag eval` hides superseded editions, as the MCP search does. A question that names a version sets
`all_editions: true`, and `research-rag eval --all-editions` runs every question with all editions.

Verify the expected location by reading the stored chunk before adding a question. Pass bars:
doc recall >= 0.95, section recall >= 0.80. Add your own questions with `source: user`; do not tune
the chunker toward them beyond one pass.
