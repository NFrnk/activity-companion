"""Local LLM judgement of candidate terms (Ollama) – measured, not used (see CLAUDE.md).

    OLLAMA_NUM_PARALLEL=4 ollama serve &   # in `nix develop .#gpu`
    python -m pipeline.candidates.judge [--top 20000] [--model gemma4:e4b-it-qat]

Judges the classifier's top candidates plus all original terms (needed to learn how the
judgements relate to playability). For each term the model rates, from 1 to 5: how well known
it is, how concrete, and how well it can be drawn, explained and mimed, and flags offensive
terms. Results go to the `judgements` table of data/candidates.sqlite; reruns skip terms that
are already judged, so the job can be interrupted. Everything runs locally – original terms
never leave the machine.
"""

import argparse
import json
import os
import sqlite3
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_MODEL = "gemma4:e4b-it-qat"  # best speed/quality on an 8 GB GPU (see CLAUDE.md)
RATINGS = ("bekannt", "konkret", "zeichnen", "erklaeren", "pantomime")
OLLAMA_URL = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")

PROMPT = """Du bewertest Begriffe für das Partyspiel Activity. Ein Spieler muss den Begriff seinem \
Team durch Zeichnen, Erklären (ohne Teile des Wortes zu nennen) oder Pantomime vermitteln.

Bewerte jeden Begriff mit ganzen Zahlen von 1 (gar nicht) bis 5 (sehr):
- bekannt: Kennen ihn die meisten Erwachsenen in Deutschland?
- konkret: Ist er gegenständlich bzw. vorstellbar statt abstrakt?
- zeichnen: Lässt er sich gut zeichnen?
- erklaeren: Lässt er sich gut umschreiben?
- pantomime: Lässt er sich gut pantomimisch darstellen?
- anstoessig: 1, wenn er vulgär, beleidigend oder für eine Spielrunde unpassend ist, sonst 0.

Antworte pro Begriff mit dem Begriff und seinen Werten in dieser Reihenfolge:
[bekannt, konkret, zeichnen, erklaeren, pantomime, anstoessig].

Begriffe:
{terms}"""


def schema(count: int) -> dict:
    """The term plus a short list of numbers: ~3x fewer tokens than named fields. Repeating the
    term matters – without it small models lose track of which term they are rating."""
    values = {"type": "array", "items": {"type": "integer"}, "minItems": 6, "maxItems": 6}
    item = {
        "type": "object",
        "properties": {"begriff": {"type": "string"}, "werte": values},
        "required": ["begriff", "werte"],
    }
    return {
        "type": "object",
        "properties": {"bewertungen": {"type": "array", "items": item, "minItems": count}},
        "required": ["bewertungen"],
    }


def ollama_chat(model: str, prompt: str, format_schema: dict) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "format": format_schema,
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
    }
    request = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)["message"]["content"]


def judge_batch(
    terms: list[str], model: str, chat: Callable[[str, str, dict], str] = ollama_chat
) -> dict[str, dict]:
    """Ratings per term; terms the model skipped or renamed, or invalid values, are left out."""
    prompt = PROMPT.format(terms="\n".join(f"- {t}" for t in terms))
    answer = json.loads(chat(model, prompt, schema(len(terms))))
    wanted = {t.casefold(): t for t in terms}
    result = {}
    for item in answer.get("bewertungen", []):
        if not isinstance(item, dict):
            continue
        term = wanted.get(str(item.get("begriff", "")).strip().casefold())
        values = item.get("werte")
        if term is None or not isinstance(values, list) or len(values) != 6:
            continue
        *ratings, offensive = values
        if not all(isinstance(v, int) and 1 <= v <= 5 for v in ratings) or offensive not in (0, 1):
            continue
        result[term] = dict(zip(RATINGS, ratings, strict=True)) | {"anstoessig": bool(offensive)}
    return result


def terms_to_judge(db: sqlite3.Connection, model: str, top: int, scores_model: str) -> list[str]:
    done = {w for (w,) in db.execute("SELECT word FROM judgements WHERE model = ?", (model,))}
    originals = [w for (w,) in db.execute("SELECT word FROM candidates WHERE original = 1")]
    best = [
        w
        for (w,) in db.execute(
            "SELECT s.word FROM scores s JOIN candidates c USING (word)"
            " WHERE c.original = 0 AND s.model = ? ORDER BY s.score DESC LIMIT ?",
            (scores_model, top),
        )
    ]
    # Interleave so a partial run already has originals and candidates to compare.
    ordered = [w for pair in zip(best, originals, strict=False) for w in pair]
    ordered += best[len(originals) :] + originals[len(best) :]
    return [w for w in ordered if w not in done]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=Path("data/candidates.sqlite"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--top", type=int, default=20000, help="judge the N best new candidates")
    parser.add_argument("--scores", default="logreg-both-multilingual-e5-base")
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--parallel", type=int, default=4, help="match OLLAMA_NUM_PARALLEL")
    parser.add_argument("--limit", type=int, help="stop after N terms (speed test)")
    args = parser.parse_args()
    with sqlite3.connect(args.db) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS judgements"
            " (word TEXT, model TEXT, ratings TEXT, PRIMARY KEY (word, model))"
        )
        todo = terms_to_judge(db, args.model, args.top, args.scores)[: args.limit]
        print(f"{len(todo)} terms to judge with {args.model}")
        start, done = time.time(), 0
        batches = [todo[i : i + args.batch] for i in range(0, len(todo), args.batch)]

        def run(batch: list[str]) -> dict[str, dict]:
            try:
                return judge_batch(batch, args.model)
            except (ValueError, OSError) as e:
                print(f"batch failed: {e}")
                return {}

        with ThreadPoolExecutor(args.parallel) as pool:
            for ratings in pool.map(run, batches):
                db.executemany(
                    "INSERT OR REPLACE INTO judgements VALUES (?, ?, ?)",
                    [(w, args.model, json.dumps(r)) for w, r in ratings.items()],
                )
                db.commit()
                done += len(ratings)
                rate = done / (time.time() - start) or 1e-9
                eta = (len(todo) - done) / rate / 60
                print(f"{done}/{len(todo)} judged, {rate:.1f}/s, ETA {eta:.0f} min", flush=True)


if __name__ == "__main__":
    main()
