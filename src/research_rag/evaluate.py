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
    # True when the question names a version: its first search keeps superseded editions.
    all_editions: bool = False

    @classmethod
    def single(cls, q: str, doc_id: str, section: str | None, source: Literal["seed", "user"]) -> Question:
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
    # (groups satisfied, groups total) for each question with two or more groups
    groups: list[tuple[int, int]] = field(default_factory=list)
    distinct_docs: list[int] = field(default_factory=list)  # distinct doc_ids in the top k, per question
    missing: dict[str, list[str]] = field(default_factory=dict)  # multi-group question -> groups it missed
    # Follow-up mode only: (groups whose document is in the first search's hits or other_sources, groups total),
    # for each question with two or more groups
    reach: list[tuple[int, int]] = field(default_factory=list)

    @property
    def group_reach(self) -> float:
        total = sum(t for _, t in self.reach)
        return sum(s for s, _ in self.reach) / total if total else 0.0

    @property
    def group_recall(self) -> float:
        total = sum(t for _, t in self.groups)
        return sum(s for s, _ in self.groups) / total if total else 0.0

    @property
    def complete(self) -> float:
        return sum(1 for s, t in self.groups if s == t) / len(self.groups) if self.groups else 0.0

    @property
    def mean_distinct_docs(self) -> float:
        return statistics.fmean(self.distinct_docs) if self.distinct_docs else 0.0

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
    all_editions = entry.get("all_editions", False)
    if not isinstance(all_editions, bool):
        raise QuestionsError(f"{where}: all_editions must be true or false, got {all_editions!r}")
    if "expected" in entry:
        expected = _parse_expected(where, entry["expected"])
    else:
        expected = ((_parse_place(where, entry),),)
    return Question(q=entry["q"], expected=expected, source=entry["source"], all_editions=all_editions)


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


def _label(group: tuple[Place, ...]) -> str:
    return " | ".join(p.doc_id + (f" §{p.section}" if p.section else "") for p in group)


def _follow_up_docs(hits, other_sources, follow: int, follow_other: int) -> list[str]:
    """Documents the client searches next: the first hit documents, then the first other_sources."""
    hit_docs = list(dict.fromkeys(h.doc_id for h in hits))[:follow - follow_other]
    return hit_docs + [s.doc_id for s in other_sources[:follow_other]]


@dataclass(frozen=True)
class _Outcome:
    """One question's searches, scored."""
    rank: int | None  # first answer hit in the first search, 1-based
    latency_s: float  # of the first search
    top: list[str]  # doc ids of the first search's hits
    doc_ok: bool  # every group's document is among all hits
    found: list[bool]  # per group: an answer hit is among all hits
    reach: int | None  # follow-up mode, multi-group only: groups whose document the first search surfaced


def _score(searcher, question: Question, k: int, follow: int, follow_other: int, follow_k: int,
           hidden: frozenset[str]) -> _Outcome:
    exclude = frozenset() if question.all_editions else hidden
    start = time.perf_counter()
    if follow:
        first = searcher.search_with_sources(question.q, k=k, exclude_ids=exclude)
        hits, other = first.hits, first.other_sources
    else:
        hits, other = searcher.search(question.q, k=k, exclude_ids=exclude), []
    latency = time.perf_counter() - start
    places = [p for group in question.expected for p in group]
    rank = next((i for i, h in enumerate(hits, start=1) if any(_is_answer(h, p) for p in places)), None)
    reach = None
    if follow and len(question.expected) > 1:
        seen = {h.doc_id for h in hits} | {s.doc_id for s in other}
        reach = sum(any(p.doc_id in seen for p in g) for g in question.expected)
    top = [h.doc_id for h in hits]
    if follow:
        for d in _follow_up_docs(hits, other, follow, follow_other):
            hits = hits + searcher.search(question.q, k=follow_k, doc_ids=[d])
    doc_ok = all(any(h.doc_id == p.doc_id for h in hits for p in group) for group in question.expected)
    found = [any(_is_answer(h, p) for h in hits for p in group) for group in question.expected]
    return _Outcome(rank, latency, top, doc_ok, found, reach)


def run_eval(searcher, questions: list[Question], k: int = 8, follow: int = 0, follow_other: int = 0,
             follow_k: int = 5, hidden: frozenset[str] = frozenset()) -> EvalResult:
    """Score one search per question; with follow > 0, also score the client's follow-up protocol.

    Follow-up mode copies the MCP client: one unfiltered search, then one doc_ids search (k=follow_k) for each
    of at most `follow` documents, `follow_other` of them taken from other_sources. Recall, groups and
    missing are scored on the union of all hits; rank, latency and distinct docs stay from the first search.
    """
    outcomes = [_score(searcher, q, k, follow, follow_other, follow_k, hidden) for q in questions]
    section_hits = section_total = 0
    misses: list[tuple[str, list[str]]] = []
    groups: list[tuple[int, int]] = []
    reach: list[tuple[int, int]] = []
    missing: dict[str, list[str]] = {}
    for question, o in zip(questions, outcomes, strict=True):
        section_ok = True
        if any(p.section is not None for group in question.expected for p in group):
            section_total += 1
            section_ok = all(o.found)
            section_hits += section_ok
        if len(question.expected) > 1:
            groups.append((sum(o.found), len(o.found)))
            if not all(o.found):
                missing[question.q] = [_label(g) for g, ok in zip(question.expected, o.found, strict=True) if not ok]
            if o.reach is not None:
                reach.append((o.reach, len(question.expected)))
        if not (o.doc_ok and section_ok):
            misses.append((question.q, o.top))
    return EvalResult(n=len(questions), doc_recall=_ratio(sum(o.doc_ok for o in outcomes), len(questions)),
                      section_recall=_ratio(section_hits, section_total), misses=misses,
                      ranks=[o.rank for o in outcomes], latencies_s=[o.latency_s for o in outcomes],
                      groups=groups, distinct_docs=[len(set(o.top)) for o in outcomes], missing=missing,
                      reach=reach)
