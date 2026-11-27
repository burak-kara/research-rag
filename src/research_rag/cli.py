from __future__ import annotations

import argparse
import sys
from typing import get_args

from research_rag.config import load_config
from research_rag.manifest import DocType, UnsupportedType, add, scan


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
    except UnsupportedType as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{'added' if new else 'exists'} {entry.id}")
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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
