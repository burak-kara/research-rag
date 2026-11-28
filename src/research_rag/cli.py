from __future__ import annotations

import argparse
import sys
from typing import get_args

import httpx
import yaml

from research_rag.config import ConfigError, load_config
from research_rag.embed import EmbedError, make_embedder
from research_rag.evaluate import DOC_BAR, SECTION_BAR, load_questions, run_eval
from research_rag.indexer import run_index, status_rows
from research_rag.manifest import DocType, OutsideLibrary, UnsupportedType, add, scan
from research_rag.search import Searcher
from research_rag.store import Store


def _cmd_scan(args: argparse.Namespace) -> int:
    report = scan(load_config(), dry_run=args.dry_run)
    for e in report.added:
        print(f"added {e.id} ({e.type}) {e.path}")
    print(f"unsupported: {len(report.unsupported)}")
    for p in report.unsupported:
        print(f"  {p}")
    print(f"missing: {len(report.missing)}")
    for p in report.missing:
        print(f"  {p}")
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
    finally:
        store.close()
    for id, type_, status, n_chunks, indexed_at, note in rows:
        print(f"{id}\t{type_}\t{status}\t{n_chunks}\t{indexed_at}\t{note}".rstrip("\t"))
    print(f"last indexed: {last or 'never'}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    cfg = load_config()
    try:
        questions = load_questions(cfg.home / "eval" / "questions.yaml")
    except (ValueError, yaml.YAMLError, OSError) as exc:
        print(f"error: eval/questions.yaml: {' '.join(str(exc).split())}", file=sys.stderr)
        return 2
    if not questions:
        print("no questions in eval/questions.yaml")
        return 0
    store = Store(cfg.index_path)
    try:
        result = run_eval(Searcher(store, make_embedder(cfg)), questions, k=args.k)
    except EmbedError as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        store.close()
    print(f"questions: {result.n} (k={args.k})")
    print(f"doc recall:     {result.doc_recall:.3f} (bar {DOC_BAR:.2f})")
    print(f"section recall: {result.section_recall:.3f} (bar {SECTION_BAR:.2f})")
    for q, doc_ids in result.misses:
        print(f"miss: {q}\n  top: {', '.join(doc_ids) or '(no hits)'}")
    return 0 if result.passed else 4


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

    p_eval = sub.add_parser("eval", help="run eval/questions.yaml and report recall@k")
    p_eval.add_argument("--k", type=int, default=8)
    p_eval.set_defaults(func=_cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
