from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import get_args

import httpx
import yaml

from research_rag.config import ConfigError, load_config, load_env_file
from research_rag.embed import EmbedError, make_embedder
from research_rag.evaluate import DOC_BAR, SECTION_BAR, load_questions, run_eval
from research_rag.fetch import run_fetch
from research_rag.indexer import run_index, status_rows
from research_rag.manifest import (DocType, Manifest, OutsideLibrary, UnsupportedType, add, edition_warnings, scan,
                           superseded_ids)
from research_rag.meta import run_meta
from research_rag.rerank import make_reranker
from research_rag.search import FTS_N, Searcher
from research_rag.store import Store


def _indexed_ids(store: Store) -> set[str]:
    return {d.id for d in store.docs() if d.status == "indexed"}


def _print_edition_warnings(cfg, indexed: set[str]) -> None:
    for line in edition_warnings(Manifest.load(cfg).entries, indexed):
        print(f"edition: {line}")


def _cmd_scan(args: argparse.Namespace) -> int:
    cfg = load_config()
    report = scan(cfg, dry_run=args.dry_run)
    for e in report.added:
        print(f"added {e.id} ({e.type}) {e.path}")
    print(f"unsupported: {len(report.unsupported)}")
    for p in report.unsupported:
        print(f"  {p}")
    print(f"missing: {len(report.missing)}")
    for p in report.missing:
        print(f"  {p}")
    print(f"duplicate: {len(report.duplicates)} (not registered; the file is left in place)")
    for p, same in report.duplicates:
        print(f"  {p} (same bytes as {same})")
    indexed: set[str] = set()
    if cfg.index_path.exists():
        store = Store(cfg.index_path)
        try:
            indexed = _indexed_ids(store)
        finally:
            store.close()
    _print_edition_warnings(cfg, indexed)
    return 0


def _cmd_add(args: argparse.Namespace) -> int:
    try:
        entry, new = add(load_config(), args.source, into=args.into, type=args.type, title=args.title,
                         edition=args.edition, cite_as=args.cite_as, origin=args.origin)
    except (UnsupportedType, OutsideLibrary) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (OSError, httpx.HTTPError) as exc:
        lines = str(exc).splitlines()  # httpx status errors add a second "more information" line
        print(f"error: {lines[0] if lines else type(exc).__name__}", file=sys.stderr)
        return 1
    print(f"{'added' if new else 'exists'} {entry.id}")
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    cfg = load_config()
    store = Store(cfg.index_path)
    try:
        report = run_index(cfg, store, make_embedder(cfg), full=args.full, only=args.only, progress=print)
    except EmbedError as exc:
        print(exc, file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        store.close()
    if report.full_rebuild_reason:
        print(f"full rebuild: {report.full_rebuild_reason}")
    for id in report.removed:
        print(f"removed {id}")
    print(f"indexed: {len(report.indexed)}, skipped: {len(report.skipped)}, "
          f"failed: {len(report.failed)}, removed: {len(report.removed)}")
    return 3 if report.failed else 0


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config()
    store = Store(cfg.index_path)
    try:
        rows = status_rows(cfg, store)
        last = store.last_indexed_at()
        indexed = _indexed_ids(store)
    finally:
        store.close()
    _print_edition_warnings(cfg, indexed)
    for id, type_, status, n_chunks, indexed_at, note in rows:
        print(f"{id}\t{type_}\t{status}\t{n_chunks}\t{indexed_at}\t{note}".rstrip("\t"))
    print(f"last indexed: {last or 'never'}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    if args.follow < 0 or args.follow_k < 1 or not 0 <= args.follow_other <= args.follow:
        print("error: need --follow ≥ 0, --follow-k ≥ 1 and 0 ≤ --follow-other ≤ --follow", file=sys.stderr)
        return 2
    if args.fts_depth < 1:
        print("error: need --fts-depth ≥ 1", file=sys.stderr)
        return 2
    cfg = load_config()
    path = Path(args.questions)
    path = path if path.is_absolute() else cfg.home / path  # never resolve from the current directory
    try:
        questions = load_questions(path)
    except (ValueError, yaml.YAMLError, OSError) as exc:
        print(f"error: {args.questions}: {' '.join(str(exc).split())}", file=sys.stderr)
        return 2
    if not questions:
        print(f"no questions in {args.questions}")
        return 0
    store = Store(cfg.index_path)
    try:
        reranker = make_reranker({**os.environ, "RESEARCH_RAG_RERANK": "1"}) if args.rerank else make_reranker()
        searcher = Searcher(store, make_embedder(cfg), reranker, fts_n=args.fts_depth)
        hidden = frozenset() if args.all_editions else superseded_ids(Manifest.load(cfg).entries, _indexed_ids(store))
        result = run_eval(searcher, questions, k=args.k, follow=args.follow, follow_other=args.follow_other,
                          follow_k=args.follow_k, hidden=hidden)
    except EmbedError as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        store.close()
    if searcher.rerank_error:
        print(f"error: {searcher.rerank_error}", file=sys.stderr)
        return 1
    print(f"questions: {result.n} (k={args.k}, rerank: {reranker.name if reranker else 'off'})")
    print(f"fts depth: {args.fts_depth}")
    print("editions: all" if args.all_editions else f"editions: latest ({len(hidden)} hidden)")
    if args.follow:
        print(f"follow-up: {args.follow} searches × k={args.follow_k}, {args.follow_other} from other_sources")
    print(f"doc recall:     {result.doc_recall:.3f} (bar {DOC_BAR:.2f})")
    print(f"section recall: {result.section_recall:.3f} (bar {SECTION_BAR:.2f})")
    print(f"MRR: {result.mrr:.3f}   recall@1: {result.recall_at(1):.3f}   recall@3: {result.recall_at(3):.3f}   "
          f"recall@{args.k}: {result.recall_at(args.k):.3f}")
    print(f"latency: p50 {result.latency(0.5) * 1000:.0f} ms, p95 {result.latency(0.95) * 1000:.0f} ms")
    print(f"distinct docs@{args.k}: {result.mean_distinct_docs:.1f} (mean)")
    if result.groups:
        print(f"multi-source: {len(result.groups)} questions, group recall@{args.k} {result.group_recall:.3f}, "
              f"complete@{args.k} {result.complete:.3f}")
        if args.follow:
            print(f"group reach: {result.group_reach:.3f}")
    for q, doc_ids in result.misses:
        print(f"miss: {q}\n  top: {', '.join(doc_ids) or '(no hits)'}")
        if q in result.missing:
            print(f"  missing: {'; '.join(result.missing[q])}")
    return 0 if result.passed else 4


def _cmd_meta(args: argparse.Namespace) -> int:
    try:
        report = run_meta(load_config(), ids=args.ids, title_search=args.title_search, apply=args.apply,
                          offline=args.offline)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for p in report.proposals:
        changes = [f"{k}={getattr(p, k)!r}" for k in ("title", "cite_as") if getattr(p, k)]
        status = "ok" if p.certain else "review"
        print("\t".join([p.id, p.source or "-", p.bibkey or "-", p.doi or "-", p.year or "-", status, *changes]))
        for note in p.notes:
            print(f"  note: {note}")
    linked = [p for p in report.proposals if p.bibkey]
    print(f"proposals: {len(report.proposals)}, with bibkey: {len(linked)}, "
          f"review: {sum(not p.certain for p in linked)}, unmatched: {len(report.proposals) - len(linked)}")
    if reembed := [p.id for p in linked if p.reembeds]:
        print(f"re-embed on next index ({len(reembed)}): {', '.join(reembed)}")
    if report.skipped_bib:
        print(f"bib entries skipped: {len(report.skipped_bib)} (secondary copies of works already in references.bib)")
    for err in report.errors:
        print(f"lookup error: {err}", file=sys.stderr)
    if args.apply:
        print(f"applied: {len(report.applied)}")
    else:
        print("dry run: nothing written (use --apply; review items apply only when named with --id)")
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    try:
        report = run_fetch(load_config(), keys=args.keys, download=args.download)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    order = ["downloaded", "would-download", "manual", "failed", "exists", "not-a-document"]
    for status in order:
        items = report.by_status(status)
        if not items:
            continue
        print(f"{status} ({len(items)}):")
        for i in items:
            print(f"  {i.key}\t{i.detail}\t{i.title[:70]}".rstrip("\t"))
    if report.by_status("downloaded"):
        print("next: uv run research-rag index")
    if not args.download:
        print("dry run: nothing downloaded (use --download)")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="research-rag", description="Local RAG over a research document library")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="register new files under library/")
    p_scan.add_argument("--dry-run", action="store_true", help="report without writing the manifest")
    p_scan.set_defaults(func=_cmd_scan)

    p_add = sub.add_parser("add", help="copy a file or URL into library/ and register it")
    p_add.add_argument("source")
    p_add.add_argument("--into", default="papers")
    p_add.add_argument("--type", choices=get_args(DocType))
    p_add.add_argument("--title")
    p_add.add_argument("--edition")
    p_add.add_argument("--cite-as", dest="cite_as")
    p_add.add_argument("--origin")
    p_add.set_defaults(func=_cmd_add)

    p_index = sub.add_parser("index", help="index new and changed documents")
    p_index.add_argument("--full", action="store_true", help="re-index every document")
    p_index.add_argument("--only", metavar="ID", help="index just this document id")
    p_index.set_defaults(func=_cmd_index)

    p_status = sub.add_parser("status", help="show per-document index status")
    p_status.set_defaults(func=_cmd_status)

    p_meta = sub.add_parser("meta", help="link documents to BibTeX entries and fill doi/authors/year")
    p_meta.add_argument("--id", dest="ids", action="append", metavar="ID", help="only this document (repeatable)")
    p_meta.add_argument("--title-search", action="store_true",
                        help="send titles to Crossref when no identifier is found (never own-work/ unless named)")
    p_meta.add_argument("--offline", action="store_true", help="use only the library's .bib files")
    p_meta.add_argument("--apply", action="store_true", help="write the proposals to the manifest")
    p_meta.set_defaults(func=_cmd_meta)

    p_fetch = sub.add_parser("fetch", help="download open-access copies of BibTeX works with no library file")
    p_fetch.add_argument("--key", dest="keys", action="append", metavar="KEY", help="only this entry (repeatable)")
    p_fetch.add_argument("--download", action="store_true", help="download and register (default: report only)")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_eval = sub.add_parser("eval", help="run eval/questions.yaml and report recall@k")
    p_eval.add_argument("--k", type=int, default=8)
    p_eval.add_argument("--questions", default="eval/questions.yaml",
                        help="questions file; a relative path is read from RESEARCH_RAG_HOME")
    p_eval.add_argument("--rerank", action="store_true", help="rerank with RESEARCH_RAG_RERANK_MODEL (default bge-reranker-v2-m3)")
    p_eval.add_argument("--follow", type=int, default=0, metavar="B",
                        help="also score up to B doc_ids follow-up searches per question, as the MCP client runs them")
    p_eval.add_argument("--follow-other", type=int, default=0, metavar="M",
                        help="take M of the B follow-up documents from other_sources (M ≤ B)")
    p_eval.add_argument("--follow-k", type=int, default=5, metavar="K", help="k of each follow-up search")
    p_eval.add_argument("--fts-depth", type=int, default=FTS_N, metavar="N",
                        help=f"chunks the full-text ranker contributes to fusion (default {FTS_N})")
    p_eval.add_argument("--all-editions", action="store_true",
                        help="keep superseded editions in every search (the behaviour before 2026-12-03)")
    p_eval.set_defaults(func=_cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        load_env_file()
        return args.func(args)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
