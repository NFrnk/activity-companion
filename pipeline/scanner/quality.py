"""Post-processing checks on confirmed cards: which terms and card numbers need another look."""

from collections import Counter
from dataclasses import dataclass

from pipeline.scanner.storage import CardRecord
from pipeline.scanner.wordcheck import WordChecker

UNSURE_CONFIDENCE = 80  # tesseract confidence below which an unedited term is suspicious


@dataclass(frozen=True)
class TermIssue:
    scan: int
    row: int
    mode: str
    text: str
    reasons: list[str]


@dataclass(frozen=True)
class NumberIssue:
    scan: int
    number: int | None
    reason: str


def term_issues(cards: list[CardRecord], checker: WordChecker) -> list[TermIssue]:
    issues = []
    for card in cards:
        for term in card.terms:
            if term.checked:
                continue
            reasons = []
            if term.ocr_confidence < UNSURE_CONFIDENCE and term.text == term.ocr_text:
                reasons.append("unsicher gelesen")
            if unknown := checker.unknown_words(term.text):
                reasons.append("unbekannt: " + ", ".join(unknown))
            if reasons:
                issues.append(TermIssue(card.scan, term.row, term.mode, term.text, reasons))
    return issues


def number_issues(cards: list[CardRecord]) -> list[NumberIssue]:
    counts = Counter(c.number for c in cards if c.number is not None)
    issues = []
    for card in cards:
        if card.number_checked:
            continue
        if card.number is None:
            issues.append(NumberIssue(card.scan, None, "keine Nummer"))
        elif counts[card.number] > 1:
            issues.append(NumberIssue(card.scan, card.number, "Nummer doppelt"))
    return issues


def missing_numbers(cards: list[CardRecord]) -> list[int]:
    """Gaps in the card numbering (cards not scanned yet, or numbers misread)."""
    numbers = {c.number for c in cards if c.number is not None}
    return sorted(set(range(1, max(numbers, default=0) + 1)) - numbers)
