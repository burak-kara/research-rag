from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

DOC_BAR = 0.95
SECTION_BAR = 0.80


@dataclass(frozen=True)
class Place:
    """Where an answer is: a document and, optionally, a section (prefix match)."""
    doc_id: str
    section: str | None = None


@dataclass
class Question:
    q: str
    # Every group is required; any one place in a group satisfies it.
    expected: tuple[tuple[Place, ...], ...]
    source: Literal["seed", "user"]

    @classmethod
    def single(cls, q: str, doc_id: str, section: str | None, source: Literal["seed", "user"]) -> "Question":
        return cls(q, ((Place(doc_id, section),),), source)


@dataclass
class EvalResult:
    n: int
    doc_recall: float
    section_recall: float
    misses: list[tuple[str, list[str]]]
    # Rank (1-based) of the first answer hit per question, None when none is in the top k. An answer
    # hit is in the expected document and, when the question names a section, covers that section.
    ranks: list[int | None] = field(default_factory=list)
    latencies_s: list[float] = field(default_factory=list)

    @property
    def mrr(self) -> float:
        return sum(1 / r for r in self.ranks if r) / len(self.ranks) if self.ranks else 0.0

    def recall_at(self, n: int) -> float:
        return sum(1 for r in self.ranks if r and r <= n) / len(self.ranks) if self.ranks else 0.0

    def latency(self, q: float) -> float:
        """Latency quantile in seconds (q=0.5 for p50)."""
        if not self.latencies_s:
            return 0.0
        if len(self.latencies_s) == 1:
            return self.latencies_s[0]
        return statistics.quantiles(self.latencies_s, n=100, method="inclusive")[round(q * 100) - 1]

    @property
    def passed(self) -> bool:
        return self.doc_recall >= DOC_BAR and self.section_recall >= SECTION_BAR


class QuestionsError(ValueError):
    """Malformed eval/questions.yaml."""


def _parse_section(where: str, section: object) -> str | None:
    if isinstance(section, float):
        raise QuestionsError(f'{where}: section must be a quoted string (e.g. "8.10"), got {section}')
    if isinstance(section, int) and not isinstance(section, bool):
        return str(section)
    if section is not None and not isinstance(section, str):
        raise QuestionsError(f"{where}: section must be a quoted string or null, got {section!r}")
    return section


def _parse_place(where: str, entry: object) -> Place:
    if not isinstance(entry, dict):
        raise QuestionsError(f"{where}: must be a mapping")
    if "doc_id" not in entry:
        raise QuestionsError(f"{where}: missing field 'doc_id'")
    if not isinstance(entry["doc_id"], str):
        raise QuestionsError(f"{where}: doc_id must be a string, got {entry['doc_id']!r}")
    return Place(entry["doc_id"], _parse_section(where, entry.get("section")))


def _parse_expected(where: str, groups: object) -> tuple[tuple[Place, ...], ...]:
    if not isinstance(groups, list) or not groups:
        raise QuestionsError(f"{where}: expected must be a non-empty list of groups")
    parsed = []
    for g, group in enumerate(groups, start=1):
        if not isinstance(group, list) or not group:
            raise QuestionsError(f"{where}: expected group {g} must be a non-empty list of places")
        parsed.append(tuple(_parse_place(f"{where}: expected group {g} place {p}", place)
                            for p, place in enumerate(group, start=1)))
    return tuple(parsed)


def _parse_question(i: int, entry: object) -> Question:
    where = f"question {i}"
    if not isinstance(entry, dict):
        raise QuestionsError(f"{where}: must be a mapping")
    if "q" not in entry:
        raise QuestionsError(f"{where}: missing field 'q'")
    if "doc_id" in entry and "expected" in entry:
        raise QuestionsError(f"{where}: give doc_id or expected, not both")
    if "expected" in entry and "section" in entry:
        raise QuestionsError(f"{where}: section goes inside expected, next to its doc_id")
    if "doc_id" not in entry and "expected" not in entry:
        raise QuestionsError(f"{where}: missing field 'doc_id' (or 'expected')")
    if "source" not in entry:
        raise QuestionsError(f"{where}: missing field 'source'")
    if not isinstance(entry["q"], str):
        raise QuestionsError(f"{where}: q must be a string, got {entry['q']!r}")
    if entry["source"] not in ("seed", "user"):
        raise QuestionsError(f"{where}: source must be 'seed' or 'user', got {entry['source']!r}")
    if "expected" in entry:
        expected = _parse_expected(where, entry["expected"])
    else:
        expected = ((_parse_place(where, entry),),)
    return Question(q=entry["q"], expected=expected, source=entry["source"])


def load_questions(path: Path) -> list[Question]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return []
    if not isinstance(data, dict):
        raise QuestionsError("top level must be a mapping with a 'questions' list")
    entries = data.get("questions")
    if entries is None:
        return []
    if not isinstance(entries, list):
        raise QuestionsError("'questions' must be a list")
    return [_parse_question(i, e) for i, e in enumerate(entries, start=1)]


def _section_matches(hit_section: str | None, expected: str) -> bool:
    return hit_section is not None and (hit_section == expected or hit_section.startswith(expected + "."))


def _ratio(hits: int, total: int) -> float:
    return hits / total if total else 1.0


def _covers(h, section: str) -> bool:
    return any(_section_matches(s, section) for s in (getattr(h, "sections", None) or [h.section]))


def _is_answer(h, place: Place) -> bool:
    return h.doc_id == place.doc_id and (place.section is None or _covers(h, place.section))


def run_eval(searcher, questions: list[Question], k: int = 8) -> EvalResult:
    doc_hits = section_hits = section_total = 0
    misses: list[tuple[str, list[str]]] = []
    ranks: list[int | None] = []
    latencies: list[float] = []
    for question in questions:
        start = time.perf_counter()
        hits = searcher.search(question.q, k=k)
        latencies.append(time.perf_counter() - start)
        place = question.expected[0][0]  # Task 2 generalises this to every group
        doc_ok = any(h.doc_id == place.doc_id for h in hits)
        doc_hits += doc_ok
        rank = next((i for i, h in enumerate(hits, start=1) if _is_answer(h, place)), None)
        ranks.append(rank)
        section_ok = True
        if place.section is not None:
            section_total += 1
            section_ok = rank is not None
            section_hits += section_ok
        if not (doc_ok and section_ok):
            misses.append((question.q, [h.doc_id for h in hits]))
    return EvalResult(n=len(questions), doc_recall=_ratio(doc_hits, len(questions)),
                      section_recall=_ratio(section_hits, section_total), misses=misses,
                      ranks=ranks, latencies_s=latencies)
