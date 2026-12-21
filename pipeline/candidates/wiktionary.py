"""Candidate terms from the German Wiktionary (kaikki.org wiktextract dump of de.wiktionary).

Keeps base-form entries (no inflected forms) that can be Activity terms: nouns, proper names
except first and last names, and multi-word phrases. Drops entries whose every sense is
obsolete, rare or regional-only. Everything else is left to the classifier.
"""

import gzip
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

POS = {"noun", "name", "phrase"}
LEMMA_CATEGORY = "Grundformeintrag (Deutsch)"
EXCLUDED_CATEGORIES = {"Nachname (Deutsch)", "Vorname (Deutsch)", "Abkürzung (Deutsch)"}
# A sense with any of these tags doesn't count as current, standard German.
UNUSUAL_TAGS = {
    "obsolete",
    "archaic",
    "outdated",
    "rare",
    "regional",
    "Austrian German",
    "Swiss Standard German",
    "abbreviation",
    "form-of",
}


@dataclass
class Candidate:
    word: str
    pos: set[str] = field(default_factory=set)
    senses: int = 0
    translations: int = 0
    synonyms: int = 0
    hypernyms: int = 0
    gloss: str = ""  # first usable gloss, for display and later features


def read_entries(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def is_candidate(entry: dict) -> bool:
    if entry.get("lang_code") != "de" or entry.get("pos") not in POS:
        return False
    categories = set(entry.get("categories", []))
    if LEMMA_CATEGORY not in categories or categories & EXCLUDED_CATEGORIES:
        return False
    return bool(_usable_senses(entry))


def _usable_senses(entry: dict) -> list[dict]:
    return [s for s in entry.get("senses", []) if not UNUSUAL_TAGS & set(s.get("tags", []))]


def candidates(entries: Iterable[dict]) -> dict[str, Candidate]:
    """Merge candidate entries by word (a word can be noun and name, or have several entries)."""
    result: dict[str, Candidate] = {}
    for entry in entries:
        if not is_candidate(entry):
            continue
        word = entry["word"].strip()
        c = result.setdefault(word, Candidate(word))
        senses = _usable_senses(entry)
        c.pos.add(entry["pos"])
        c.senses += len(senses)
        c.translations += len(entry.get("translations", []))
        c.synonyms += len(entry.get("synonyms", []))
        c.hypernyms += len(entry.get("hypernyms", []))
        if not c.gloss:
            c.gloss = next((g for s in senses for g in s.get("glosses", []) if g), "")
    return result
