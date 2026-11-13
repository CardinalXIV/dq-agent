"""Scoring: compare the cells a rule set flags with the injected ground truth.

The unit is a cell ``(row, column)``.

* A system's *detections* are the cells that fail at least one of its rules.
* True positive: a detected cell that carries an injected error.
* False positive: a detected cell that is clean.
* False negative: an injected error no rule flagged.

Per error type:

* recall(T)    = injected errors of type T that were detected / all injected errors of type T
* precision(T) = TP(T) / (TP(T) + FP(T)), where FP(T) counts clean cells flagged by a rule
  whose type targets T (not_null -> null, unique -> duplicate, ...). ``regex`` targets no
  single error type; its false positives count under "other" and in the overall figures.

A true positive is credited to the type of the injected error regardless of
which rule caught it (a regex that catches a malformed date is a correct
detection of a bad_date).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from server import tools

from .inject import ERROR_TYPES, InjectedError

RULE_TARGET = {
    "not_null": "null",
    "unique": "duplicate",
    "in_range": "out_of_range",
    "date_format": "bad_date",
    "in_set": "invalid_category",
    "foreign_key": "broken_fk",
    "regex": "other",
}
SCORED_TYPES = (*ERROR_TYPES, "other")

Cell = tuple[int, str]


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: Counts) -> Counts:
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None

    @property
    def f1(self) -> float | None:
        p, r = self.precision, self.recall
        if p is None or r is None:
            return None
        return 2 * p * r / (p + r) if p + r else 0.0


@dataclass
class Score:
    overall: Counts = field(default_factory=Counts)
    by_type: dict[str, Counts] = field(default_factory=lambda: {t: Counts() for t in SCORED_TYPES})

    def __add__(self, other: Score) -> Score:
        return Score(
            self.overall + other.overall,
            {t: self.by_type[t] + other.by_type[t] for t in SCORED_TYPES},
        )


def detect(csv: str | Path, rules: Iterable[dict[str, Any]]) -> dict[Cell, set[str]]:
    """Cells flagged by ``rules`` mapped to the error types those rules target.

    Rules that cannot be evaluated (they should not exist: the server validated
    them) are skipped rather than aborting the scoring.
    """
    flagged: dict[Cell, set[str]] = {}
    for rule in rules:
        try:
            rows = tools.failing_rows(str(csv), rule)
        except tools.ToolError:
            continue
        for row in rows:
            flagged.setdefault((row, rule["column"]), set()).add(RULE_TARGET[rule["type"]])
    return flagged


def score(detections: dict[Cell, set[str]], truth: Iterable[InjectedError]) -> Score:
    result = Score()
    truth_cells = {(e.row, e.column): e.error_type for e in truth}
    for cell, error_type in truth_cells.items():
        hit = cell in detections
        result.overall.tp += hit
        result.overall.fn += not hit
        result.by_type[error_type].tp += hit
        result.by_type[error_type].fn += not hit
    for cell, targets in detections.items():
        if cell in truth_cells:
            continue
        result.overall.fp += 1
        for target in targets:
            result.by_type[target].fp += 1
    return result
