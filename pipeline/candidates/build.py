"""Build the candidate pool: data/candidates.sqlite with one row per candidate term.

    python -m pipeline.candidates.build [--source data/sources/dewiktionary-raw.jsonl.gz]

Original card terms that appear in a source stay in the table with `original = 1`: they are
training positives with exactly the same features as the candidates, and must never be played.
"""

import argparse
import json
import sqlite3
from pathlib import Path

from wordfreq import zipf_frequency

from pipeline.candidates import wiktionary
from pipeline.scanner import storage
from pipeline.scanner.wordcheck import WordChecker

DEFAULT_SOURCE = Path("data/sources/dewiktionary-raw.jsonl.gz")

SCHEMA = """
CREATE TABLE candidates (
    word TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    pos TEXT NOT NULL,           -- JSON list
    original INTEGER NOT NULL,   -- 1 = on an original card (training only, never play)
    zipf REAL NOT NULL,          -- wordfreq Zipf frequency of the whole term
    length INTEGER NOT NULL,
    words INTEGER NOT NULL,
    known_words INTEGER NOT NULL, -- 1 if every word is known or a compound of known words
    senses INTEGER NOT NULL,
    translations INTEGER NOT NULL,
    synonyms INTEGER NOT NULL,
    hypernyms INTEGER NOT NULL,
    gloss TEXT NOT NULL
)
"""


def original_terms(scans_dir: Path) -> set[str]:
    return {t.text.casefold() for card in storage.load_cards(scans_dir) for t in card.terms}


def build(source: Path, scans_dir: Path, out: Path) -> tuple[int, int]:
    pool = wiktionary.candidates(wiktionary.read_entries(source))
    originals = original_terms(scans_dir)
    checker = WordChecker.german()
    tmp = out.with_name(out.name + ".tmp")
    tmp.unlink(missing_ok=True)
    with sqlite3.connect(tmp) as db:
        db.execute(SCHEMA)
        db.executemany(
            "INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                (
                    c.word,
                    "wiktionary",
                    json.dumps(sorted(c.pos)),
                    int(c.word.casefold() in originals),
                    zipf_frequency(c.word, "de"),
                    len(c.word),
                    len(c.word.split()),
                    int(not checker.unknown_words(c.word)),
                    c.senses,
                    c.translations,
                    c.synonyms,
                    c.hypernyms,
                    c.gloss,
                )
                for c in pool.values()
            ),
        )
        found = db.execute("SELECT COUNT(*) FROM candidates WHERE original = 1").fetchone()[0]
    tmp.replace(out)
    return len(pool), found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source", type=Path, default=Path("data/sources/dewiktionary-raw.jsonl.gz")
    )
    parser.add_argument("--scans", type=Path, default=Path("data/scans"))
    parser.add_argument("--out", type=Path, default=Path("data/candidates.sqlite"))
    args = parser.parse_args()
    total, originals = build(args.source, args.scans, args.out)
    print(f"{total} candidates ({originals} of them original terms) -> {args.out}")


if __name__ == "__main__":
    main()
