"""Playability classifier: which candidates look like Activity terms?

    python -m pipeline.candidates.classify [--evaluate] [--model intfloat/multilingual-e5-base]

Positives are the original card terms in the pool; all other candidates are unlabelled
(mostly unsuitable, but with good terms among them – "PU learning"). Treating unlabelled as
negative still ranks well: good candidates end up close to the originals. Scores are written
to the `scores` table of data/candidates.sqlite.

--evaluate runs 5-fold cross-validation: held-out originals are ranked among held-out
unlabelled candidates, reporting AUC and how many originals land in the top 5 % / 10 %.
"""

import argparse
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.candidates.embed import DEFAULT_MODEL, load_embeddings
from pipeline.candidates.judge import DEFAULT_MODEL as DEFAULT_JUDGE
from pipeline.candidates.judge import RATINGS

NUMERIC = [
    "zipf",
    "length",
    "words",
    "known_words",
    "senses",
    "translations",
    "synonyms",
    "hypernyms",
]
COUNTS = {"senses", "translations", "synonyms", "hypernyms"}  # log-scaled


@dataclass
class Dataset:
    words: list[str]
    numeric: np.ndarray  # (n, k)
    embeddings: np.ndarray | None  # (n, d)
    original: np.ndarray  # (n,) bool

    def features(self, kind: str) -> np.ndarray:
        if kind == "numeric":
            return self.numeric
        if kind == "embedding":
            return self.embeddings
        return np.hstack([self.numeric, self.embeddings])


def load_dataset(db_path: Path, model: str | None) -> Dataset:
    with sqlite3.connect(db_path) as db:
        rows = db.execute(
            f"SELECT word, original, pos, {', '.join(NUMERIC)} FROM candidates"
        ).fetchall()
    words = [r[0] for r in rows]
    original = np.array([r[1] for r in rows], dtype=bool)
    numeric = []
    for r in rows:
        pos = set(json.loads(r[2]))
        values = [
            np.log1p(v) if name in COUNTS else float(v)
            for name, v in zip(NUMERIC, r[3:], strict=True)
        ]
        numeric.append([*values, "name" in pos, "phrase" in pos])
    embeddings = None
    if model:
        vectors = load_embeddings(model)
        embeddings = np.stack([vectors[w] for w in words])
    return Dataset(words, np.array(numeric, dtype=np.float32), embeddings, original)


def make_model() -> object:
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)
    )


def evaluate(x: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0) -> dict[str, float]:
    """Cross-validated ranking quality of originals (y=1) among unlabelled candidates (y=0)."""
    pos, unl = np.flatnonzero(y), np.flatnonzero(~y)
    rng = np.random.default_rng(seed)
    unl = rng.permutation(unl)
    aucs, top5, top10 = [], [], []
    for (pos_train, pos_test), unl_test in zip(
        KFold(folds, shuffle=True, random_state=seed).split(pos),
        np.array_split(unl, folds),
        strict=True,
    ):
        train = np.concatenate([pos[pos_train], np.setdiff1d(unl, unl_test)])
        model = make_model().fit(x[train], y[train])
        s_pos = model.decision_function(x[pos[pos_test]])
        s_unl = model.decision_function(x[unl_test])
        aucs.append(
            roc_auc_score(np.r_[np.ones(len(s_pos)), np.zeros(len(s_unl))], np.r_[s_pos, s_unl])
        )
        top5.append(np.mean(s_pos >= np.quantile(s_unl, 0.95)))
        top10.append(np.mean(s_pos >= np.quantile(s_unl, 0.90)))
    return {"auc": np.mean(aucs), "top5%": np.mean(top5), "top10%": np.mean(top10)}


def oof_scores(x: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Each row scored by a model that did not see it in training (fair input for stage 2)."""
    scores = np.zeros(len(y))
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, y):
        scores[test] = make_model().fit(x[train], y[train]).decision_function(x[test])
    return scores


def load_judgements(db_path: Path, judge_model: str) -> dict[str, list[float]]:
    with sqlite3.connect(db_path) as db:
        rows = db.execute("SELECT word, ratings FROM judgements WHERE model = ?", (judge_model,))
        return {
            w: [r[k] for k in (*RATINGS, "anstoessig")]
            for w, r in ((w, json.loads(raw)) for w, raw in rows)
        }


def evaluate_rerank(data: Dataset, kind: str, judge_model: str, db_path: Path) -> None:
    """Does adding LLM ratings to the stage-1 score rank originals better among top candidates?"""
    judged = load_judgements(db_path, judge_model)
    stage1 = oof_scores(data.features(kind), data.original)
    idx = np.array([i for i, w in enumerate(data.words) if w in judged])
    y = data.original[idx]
    llm = np.array([judged[data.words[i]] for i in idx], dtype=np.float32)
    print(f"judged: {y.sum()} originals, {(~y).sum()} candidates")
    for name, x in (
        ("stage-1 score", stage1[idx, None]),
        ("LLM ratings only", llm),
        ("stage-1 + LLM", np.hstack([stage1[idx, None], llm])),
    ):
        metrics = evaluate(x, y)
        print(f"{name:17}", "  ".join(f"{k} {v:.3f}" for k, v in metrics.items()))


def write_scores(db_path: Path, words: list[str], scores: np.ndarray, model_name: str) -> None:
    with sqlite3.connect(db_path) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS scores"
            " (word TEXT, model TEXT, score REAL, PRIMARY KEY (word, model))"
        )
        db.execute("DELETE FROM scores WHERE model = ?", (model_name,))
        db.executemany(
            "INSERT INTO scores VALUES (?, ?, ?)",
            zip(words, [model_name] * len(words), scores.tolist(), strict=True),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=Path("data/candidates.sqlite"))
    parser.add_argument("--model", default=DEFAULT_MODEL, help="embedding model ('' for none)")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument(
        "--rerank",
        metavar="JUDGE_MODEL",
        nargs="?",
        const=DEFAULT_JUDGE,
        help="evaluate adding LLM judgements (stage 2) and exit",
    )
    parser.add_argument("--show", type=int, default=40, help="print the top N new candidates")
    args = parser.parse_args()
    data = load_dataset(args.db, args.model or None)
    y = data.original
    kinds = ["numeric"] + (["embedding", "both"] if data.embeddings is not None else [])
    if args.rerank:
        evaluate_rerank(data, kinds[-1], args.rerank, args.db)
        return
    if args.evaluate:
        for kind in kinds:
            metrics = evaluate(data.features(kind), y)
            print(f"{kind:10}", "  ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
    kind = kinds[-1]
    model = make_model().fit(data.features(kind), y)
    scores = model.decision_function(data.features(kind))
    name = f"logreg-{kind}" + (f"-{args.model.split('/')[-1]}" if kind != "numeric" else "")
    write_scores(args.db, data.words, scores, name)
    new = [(s, w) for s, w, o in zip(scores, data.words, y, strict=True) if not o]
    new.sort(reverse=True)
    print(f"scores -> {args.db} (model {name}); top new candidates:")
    print(", ".join(w for _, w in new[: args.show]))


if __name__ == "__main__":
    main()
