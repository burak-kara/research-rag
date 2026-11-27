from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

DOC_BAR = 0.95
SECTION_BAR = 0.80


@dataclass
class Question:
    q: str
    doc_id: str
    section: str | None
    source: Literal["seed", "user"]


@dataclass
class EvalResult:
    n: int
    doc_recall: float
    section_recall: float
    misses: list[tuple[str, list[str]]]

    @property
    def passed(self) -> bool:
        return self.doc_recall >= DOC_BAR and self.section_recall >= SECTION_BAR


def load_questions(path: Path) -> list[Question]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [Question(q=e["q"], doc_id=e["doc_id"], section=e.get("section"), source=e["source"])
            for e in data.get("questions") or []]


def _section_matches(hit_section: str | None, expected: str) -> bool:
    return hit_section is not None and (hit_section == expected or hit_section.startswith(expected + "."))


def _ratio(hits: int, total: int) -> float:
    return hits / total if total else 1.0


def run_eval(searcher, questions: list[Question], k: int = 8) -> EvalResult:
    doc_hits = section_hits = section_total = 0
    misses: list[tuple[str, list[str]]] = []
    for question in questions:
        hits = searcher.search(question.q, k=k)
        doc_ok = any(h.doc_id == question.doc_id for h in hits)
        doc_hits += doc_ok
        section_ok = True
        if question.section is not None:
            section_total += 1
            section_ok = any(h.doc_id == question.doc_id and _section_matches(h.section, question.section)
                             for h in hits)
            section_hits += section_ok
        if not (doc_ok and section_ok):
            misses.append((question.q, [h.doc_id for h in hits]))
    return EvalResult(n=len(questions), doc_recall=_ratio(doc_hits, len(questions)),
                      section_recall=_ratio(section_hits, section_total), misses=misses)
