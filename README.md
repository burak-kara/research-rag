# research-rag

Local retrieval-augmented search over a research library of papers, specifications and
Internet-Drafts. research-rag parses and chunks your documents, embeds them with a local
[Ollama](https://ollama.com) model, and searches them with hybrid BM25 + vector ranking. Claude Code
queries the index through an MCP server and cites every passage it uses.

- **Local:** documents, index and embeddings stay on your machine. Only `research-rag meta` and `research-rag fetch`
  go online, and by default they send public identifiers only (DOI, arXiv id, draft name) to Crossref,
  arXiv, the IETF datatracker and OpenAlex.
- **Structure-aware:** PDFs and HTML are parsed with [Docling](https://github.com/docling-project/docling),
  and plain-text Internet-Drafts with a dedicated parser. Chunks follow sections, so every hit carries
  a section number and a page or anchor.
- **Citable:** each hit comes with a ready-made citation, and `verify_quote` checks that a quoted
  sentence really appears in a document.
- **Edition-aware:** every edition of a spec is indexed, and search returns the latest one unless you
  ask for another.

## How it works

```
library/  ──scan──▶  manifest.json  ──index──▶  parse ▶ chunk ▶ embed (Ollama) ▶ SQLite (vectors + FTS5)
                                                                                        │
                    Claude Code ◀──── MCP: search, expand, list_documents, bibtex, verify_quote
```

Search runs a BM25 ranker (SQLite FTS5) and a vector ranker side by side and fuses them with
reciprocal rank fusion. The index lives in `index/`. When the embedding model, prefixes or chunker version
change, the next `research-rag index` rebuilds it from scratch, so vectors from different setups never mix.

## Requirements

- [uv](https://docs.astral.sh/uv/) and Python 3.12
- [Ollama](https://ollama.com), running locally, with the `embeddinggemma-2` model

Docling downloads its models the first time it parses a document.

## Quick start

```sh
git clone https://github.com/burak-kara/research-rag.git
cd research-rag
uv sync
ollama pull embeddinggemma-2     # start Ollama first (`ollama serve`) if it is not running

uv run research-rag add ~/Downloads/rfc9000.pdf --into specs --cite-as "RFC 9000" \
  --title "QUIC: A UDP-Based Multiplexed and Secure Transport"
uv run research-rag index
uv run research-rag status
```

Then [register the MCP server](#mcp-server) and ask Claude Code a question about your documents.

## Configuration

Settings come from the environment or from `$RESEARCH_RAG_HOME/.env` (`cp .env.example .env`; `.env` is
gitignored). research-rag reads `.env` from the research-rag home only, never from the current directory. A variable
already set in the environment wins, and a blank value counts as unset.

| Variable | Default | Purpose |
|----------|---------|---------|
| `RESEARCH_RAG_HOME` | the repo root, when run inside it | Absolute path holding `library/`, `index/` and `.env`. Required when running elsewhere; cannot be set in `.env`. |
| `RESEARCH_RAG_OLLAMA_URL` | `http://localhost:11434` | Ollama server. |
| `RESEARCH_RAG_MODEL` | `embeddinggemma-2` | Embedding model. Changing it rebuilds the index on the next `research-rag index`. |
| `RESEARCH_RAG_OPENALEX_KEY` | unset | Free OpenAlex key for `research-rag fetch` (10× the keyless daily budget). Sent only to OpenAlex. |
| `RESEARCH_RAG_CROSSREF_MAILTO` | unset | Contact email for Crossref's polite pool (`research-rag meta`). |
| `RESEARCH_RAG_RERANK` | off | `1` turns on the experimental reranker. See [Reranking](#reranking-experimental). |
| `RESEARCH_RAG_RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder used when reranking is on. |

## Library

Documents live under `$RESEARCH_RAG_HOME/library/`, in any folder structure you like. `library/manifest.json`,
written by `research-rag scan` and `research-rag add`, records each document's id, path, hash, title, `cite_as`, type
and edition. Keep `library/` under version control if you want it recoverable; `index/` is derived and
gitignored.

| Extension | Treated as |
|-----------|------------|
| `.pdf` | paper or PDF spec (parsed with Docling; scanned pages are OCRed) |
| `.html`, `.htm` | HTML spec |
| `.txt` | plain-text Internet-Draft |

Anything else is unsupported: `research-rag scan` lists it, and `research-rag add` exits with code 2.
`library/.ragignore` (gitignore syntax) excludes files from `research-rag scan`, for example LaTeX sources next
to their compiled PDF.

**Metadata.** After `research-rag scan`, open `library/manifest.json` and set `title`, `cite_as` and `edition`
for new entries, or let `research-rag meta` fill them from BibTeX. Citations use `cite_as`, so it should name
the edition (for example `ISO/IEC 23000-19:2024`, `draft-ietf-moq-transport-23`, `Doe et al. 2024`).

**Editions.** When you add a newer edition, set `superseded_by` on each older entry to the new entry's
id (for example `"superseded_by": "draft-ietf-moq-transport-23"` on `draft-ietf-moq-transport-22`).
Older editions stay indexed, but search hides them once the newer one is indexed; a search still
reaches them when `doc_ids` names them or `all_editions` is set. `research-rag scan` and `research-rag status` print an
`edition:` line for a `superseded_by` that names a missing or unindexed document, and for a draft with
several editions and no `superseded_by`.

## Commands

All commands run as `uv run research-rag <command>`.

| Command | What it does |
|---------|--------------|
| `scan [--dry-run]` | Register new files under `library/`. A byte-identical copy of a registered document is reported as `duplicate` and left in place. |
| `add SOURCE [--into DIR] [--type T] [--title …] [--edition …] [--cite-as …] [--origin …]` | Copy a file or URL into `library/` and register it. A duplicate prints the existing id and changes nothing. |
| `index [--full] [--only ID]` | Index new and changed documents. A failing document is recorded with its error and never stops the run; exit code 3 means at least one failed. |
| `status` | Per-document id, type, status, chunk count, indexing time and note, then the time of the last index write. |
| `meta [--apply] [--id ID] [--offline] [--title-search]` | Link documents to BibTeX entries and fill `doi`, `authors`, `year` and `bibkey`. See [BibTeX](#bibtex). |
| `fetch [--download] [--key KEY]` | Download open-access copies of BibTeX works that have no file yet. See [Open-access downloads](#open-access-downloads). |
| `eval [--k K] [--questions FILE] …` | Measure retrieval quality. See [Evaluation](#evaluation). |

## MCP server

Register the server with Claude Code:

```sh
claude mcp add --scope user research-rag -e RESEARCH_RAG_HOME=/path/to/research-rag -- uv run --directory /path/to/research-rag research-rag-mcp
claude mcp list   # research-rag should show as connected
```

| Tool | What it does |
|------|--------------|
| `search` | Hybrid search, top 8 by default, with optional `doc_ids` and `doc_types` filters. Superseded editions are hidden unless `doc_ids` names them or `all_editions` is true. Each hit carries its citation and `bibkey`, and the result carries the matching BibTeX entries. |
| `expand` | Neighbouring chunks of a hit, to read a passage in context. |
| `list_documents` | The library's documents, with each one's `superseded_by`. |
| `bibtex` | Look up BibTeX entries by key, DOI or title/author words, including works with no file in the library. |
| `verify_quote` | Check that a quoted sentence appears in a document's indexed text. |

`verify_quote(doc_id, quote)` returns the chunks that hold the quote. The comparison keeps only letters
and digits after NFKC normalisation, so line breaks, hyphenation, quotation marks and ligatures do not
matter, but a changed word or a changed case (`MUST` against `must`) does. A quote can span two chunks
and needs at least 20 letters or digits. When an Internet-Draft quote is not found, `other_editions`
names the editions of the same draft that contain it. The check reads the index, not the source file,
so take clause and step numbers from the source file.

### Citation format

```
{cite_as}, §{section}, p. {page}            # papers, PDF specs, Internet-Drafts
{cite_as}, §{section}, {path}#{anchor}      # HTML specs
```

Without a section number, the section part falls back to the last heading in quotes, and it is left
out when there is neither. Pages use the printed page label when the PDF has one.

## BibTeX

Every `.bib` file under `library/` is read on demand, with no re-index needed after an edit:

- `library/references.bib` is primary. Keep it deduplicated: one entry per key, one key per work.
- Other `.bib` files (for example a thesis's references) only add works whose key, DOI and title are
  all new. Their other entries are skipped, so an old copy cannot revive a merged key.
- A document's manifest `bibkey` links it to its entry. `research-rag scan` ignores `.bib` files.

`research-rag meta` proposes links and metadata; `--apply` writes them:

```sh
uv run research-rag meta                    # dry run: .bib files first, then Crossref / arXiv / datatracker
uv run research-rag meta --apply            # write the verified proposals
uv run research-rag meta --id ID --apply    # also apply a proposal marked "review" for this document
uv run research-rag meta --offline          # use only the library's .bib files
uv run research-rag meta --title-search     # send titles to Crossref when no identifier is found
```

By default only public identifiers are sent. `--title-search` also sends titles, except for documents
under `own-work/` (meant for unpublished work) unless they are named with `--id`. `meta` changes
`title` and `cite_as` only where they still hold the scan default, and lists the documents that will
re-embed. `--apply` inserts new entries from Crossref, arXiv and the datatracker into `references.bib`
at their place in key order (case-insensitive); the rest of the file stays byte-for-byte, and a key
the file already has in any case is never added again.

## Open-access downloads

`research-rag fetch` finds legal open-access copies of BibTeX works that have no file in the library. It prints
a report by default; `--download` saves each file, checks it, registers it and links its `bibkey`:

```sh
uv run research-rag fetch                   # dry run: what can be downloaded, what needs a manual download
uv run research-rag fetch --download        # download, then run `uv run research-rag index`
uv run research-rag fetch --key KEY --download
```

Sources are arXiv, the IETF archive, the RFC Editor and OpenAlex's open-access locations for a DOI.
Each location is tried in turn until one gives the right file; a HAL record with no PDF link is
fetched from `<record>/document`. A file is kept only if it is a real PDF (or plain-text draft) and its
first page carries at least 80% of the title's words. research-rag never bypasses a paywall: paywalled works,
and works whose every open-access copy fails, are listed as `manual` with each link and the reason.
Websites, repositories and books are listed as `not-a-document`.

## Evaluation

`research-rag eval` measures retrieval against a questions file (default `eval/questions.yaml`): doc and section
recall at k, MRR, recall@1/3 and search latency.

```sh
uv run research-rag eval --k 8
uv run research-rag eval --questions my-questions.yaml --follow 8   # also score doc_ids follow-up searches
uv run research-rag eval --rerank                           # with the experimental reranker
```

Each question names the document and section that answer it:

```yaml
questions:
  - q: "What does the FOO header specify?"
    doc_id: example-spec-02   # manifest id of the answering document
    section: "4.4.3"          # quoted string, or null; prefix match (4.4 matches 4.4.3)
    source: user              # seed = drafted with the library, user = yours
```

When the answer is in several places, give `expected` instead of `doc_id` and `section`: a list of
groups, where every group is required and any one place in a group satisfies it. `doc_id` plus
`section` is shorthand for one group with one place.

```yaml
  - q: "How do the two example specs define FOO?"
    expected:
      - [{doc_id: example-spec-02, section: "7"}]
      - [{doc_id: other-spec-05}, {doc_id: other-spec-04}]
    source: user
```

`research-rag eval` hides superseded editions, as the MCP search does. A question that names a version sets
`all_editions: true`, and `--all-editions` runs every question with all editions.

Other options:

- `--follow B` mimics the MCP client: after the first search, it runs up to B searches filtered to one
  document each (`--follow-k`, default 5), on the documents of the first search's hits. Recall and groups
  are scored on all the hits; rank, MRR and latency come from the first search.
- `--follow-other M` takes the last M of those B documents from the documents that matched below the
  top k, which the MCP server does not return. It measures a client that could see them; `group reach`
  is the share of groups whose document appears in the first search's hits or in that list.
- `--fts-depth N` sets how many chunks the full-text ranker contributes to fusion (default 50, the same
  as the vector ranker). The MCP server always uses the default.

Before adding a question, read the stored chunk to confirm where the answer is. Pass bars: doc recall
≥ 0.95, section recall ≥ 0.80. Tune the chunker toward your own questions at most once.

### Reranking (experimental)

`RESEARCH_RAG_RERANK=1` turns on a local cross-encoder for the MCP server (`RESEARCH_RAG_RERANK_MODEL`, default
`BAAI/bge-reranker-v2-m3`, a 2.2 GB download on first use). It reorders the top 15 fused hits, reading
the first 512 tokens of each, and must be a sequence-classification model. On an M1 Pro it adds about
1.5 s per query (p50; p95 up to 3.9 s). It is off by default because it lowered MRR on our evaluation
questions (0.794 → 0.724). If it fails to load, search falls back to the fused order and says so in
its `note`.

## Development

```sh
uv run pytest                  # all tests
uv run pytest -m "not slow"    # skip the tests that load Docling models
```

Agent instructions and the project's design constraints are in [CLAUDE.md](CLAUDE.md).

## License

[MIT](LICENSE)
