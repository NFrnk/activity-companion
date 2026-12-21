"""Sentence embeddings for all candidates, cached in data/embeddings/<model>.npz.

    python -m pipeline.candidates.embed [--model intfloat/multilingual-e5-base] [--limit N]

Embeddings depend only on the term text, so they are computed once per model and reused by
every classifier run. Models are downloaded to data/models/.
"""

import argparse
import sqlite3
import time
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "intfloat/multilingual-e5-base"
MODELS_DIR = Path("data/models")
EMBEDDINGS_DIR = Path("data/embeddings")


def embeddings_path(model: str) -> Path:
    return EMBEDDINGS_DIR / (model.replace("/", "__") + ".npz")


def load_embeddings(model: str = DEFAULT_MODEL) -> dict[str, np.ndarray]:
    data = np.load(embeddings_path(model))
    return dict(zip(data["words"].tolist(), data["vectors"], strict=True))


def embed(words: list[str], model: str = DEFAULT_MODEL, batch_size: int = 256) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model, cache_folder=str(MODELS_DIR))
    # e5 models expect a "query: " prefix for short texts used symmetrically.
    texts = [f"query: {w}" for w in words] if "e5" in model else words
    return encoder.encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True
    ).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--db", type=Path, default=Path("data/candidates.sqlite"))
    parser.add_argument("--limit", type=int, help="only embed the first N terms (speed test)")
    args = parser.parse_args()
    with sqlite3.connect(args.db) as db:
        words = [w for (w,) in db.execute("SELECT word FROM candidates ORDER BY word")]
    words = words[: args.limit] if args.limit else words
    start = time.time()
    vectors = embed(words, args.model)
    print(f"{len(words)} terms in {time.time() - start:.0f}s, dim {vectors.shape[1]}")
    if not args.limit:
        EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(embeddings_path(args.model), words=np.array(words), vectors=vectors)
        print("->", embeddings_path(args.model))


if __name__ == "__main__":
    main()
