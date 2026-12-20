# Activity Companion

A self-hosted web app that replaces the **cards and hourglass** of the party game *Activity* (Piatnik).
The physical board stays on the table; the app draws terms, runs the timer and learns from play.

## Why this exists
- The owner knows most original card terms by heart → unfair advantage. The app needs **new terms**.
- Not every word is playable → a **playability classifier** filters candidate terms.
- Printed point values (3/4/5) are often wrong for a group → **ratings from play feedback** adjust difficulty.
- House rules will be added later → rules must be **configuration, not code**.

## Key decisions
- **Language:** all terms and UI text are **German**. Code, comments and docs in English.
- **Original card terms are training data only.** They are never in the default play pool.
  They must **never be committed** – scans and extracted lists live in `data/` (gitignored) or a private repo.
- Keep it simple: one Python service, server-rendered UI, SQLite. No SPA framework.
- **Nix for everything:** dev environment, packages and the Docker image come from one `flake.nix`.
  Dev machine and home server both run NixOS. No `pip install`, no Dockerfile.
- Log every play raw. Ratings are derived data and can always be recomputed.

## Stack
- Python 3.14 (default `python3` of the pinned nixpkgs; all app and pipeline deps are in the binary cache for it), FastAPI, SQLModel (SQLite), Alembic
- Jinja2 templates + HTMX, minimal vanilla JS (timer, wake lock). Installable as PWA, mobile-first.
- ML/offline: sentence-transformers (e.g. `intfloat/multilingual-e5-base`), `wordfreq`, spaCy `de_core_news_sm`, scikit-learn
- OCR: Tesseract (`deu`) via `pytesseract`
- Tooling: `ruff`, `pytest`, `alembic` – all provided by the dev shell
- Deployment: OCI image built by Nix, run on the home server (podman via `oci-containers`) behind its Caddy reverse proxy

## Nix setup
- `flake.nix` with `nixpkgs` pinned to the current stable release, `nixos-26.11` (`flake.lock` committed). Python dependencies come from
  `python3Packages` in nixpkgs; `pyproject.toml` holds project metadata and tool config (ruff, pytest).
  If a needed package is missing from nixpkgs, package it in `nix/` rather than mixing in pip;
  switch to `uv2nix` only if that becomes a recurring problem (discuss first).
- **Two dependency sets**, so the app image stays small:
  - `app` – FastAPI, uvicorn, SQLModel, Alembic, Jinja2, python-multipart
  - `pipeline` – adds sentence-transformers/torch (CPU), scikit-learn, spaCy + German model, wordfreq,
    pytesseract + tesseract with `deu` data
- Flake outputs:
  - `devShells.default` – app deps + dev tools; `nix develop` (direnv `use flake` optional).
    Pipeline deps are added when the pipeline work starts (roadmap step 2), not before.
  - `packages.app` – the app built with `buildPythonApplication`
  - `packages.dockerImage` – `dockerTools.streamLayeredImage` with only `packages.app`; non-root user,
    `/data` volume for the SQLite db, port 8000
  - `apps.default` – run the dev server (uvicorn with reload)
  - `checks` – ruff + pytest, so `nix flake check` is the CI gate
- Build & load the image: `nix build .#dockerImage && ./result | docker load` (or `podman load`)
- The pipeline is not part of the image. It runs from the dev shell (or a separate `packages.pipeline`)
  and writes results (approved terms, ratings, model artifacts) into the database / `data/`.
- Later option, not now: a NixOS module for the home server instead of the Docker image.

## Repo layout
```
flake.nix   dev shell, packages, docker image, checks
nix/        extra Nix expressions (custom packages, image definition)
app/        FastAPI app: routers, models, templates, static
pipeline/   offline jobs: OCR import, candidate generation, embeddings, classifier, rating recompute
data/       gitignored: scans, original terms, sqlite db, model artifacts
notebooks/  exploration
tests/
```

## Domain model (core)
- **Term**: text, source (`original` | `generated` | `custom`), status (`candidate` | `approved` | `rejected`),
  suitability per mode, rating + rating deviation per mode, points (3/4/5) per mode, embedding
- **Mode**: `erklaeren` (explain), `zeichnen` (draw), `pantomime` (mime)
- **Play**: term, mode, offered points, guessed (bool), seconds used, skipped, optional feedback
  (`zu_leicht` | `zu_schwer` | `unspielbar`), game id, timestamp
- **Game / Team**: optional in MVP; needed later for team-strength-aware ratings
- **RuleSet**: timer seconds, active modes, "alle spielen" on/off, skip penalty, pool mix (e.g. % custom terms)

## Core flow (one turn)
1. Pick mode (= colour of the board field) and points (3/4/5); optional "alle spielen".
2. Term is hidden until the active player taps to reveal (others must not see it).
3. Timer runs (default 60 s), sound + vibration at the end, screen stays awake.
4. Record result: guessed / not guessed / skipped, optional feedback.
5. Terms are not repeated within a game.

## Rating system
- Each play is a "match" between term (per mode) and team. Start with **Glicko-2** (Elo with uncertainty).
- Signals: guessed or not (primary), time used (fast guess = clearer win), explicit feedback (small nudge).
- Map rating → 3/4/5 by quantiles, with **hysteresis**: change level only after a minimum number of plays
  and a clear boundary crossing.
- Initial rating comes from the classifier's difficulty estimate (or original points).
- Later: offline IRT fit (team ability vs. term difficulty) from the raw play log.

## Playability pipeline
- Candidates: German frequency lists (`wordfreq`, Leipzig corpora), Wiktionary/OpenThesaurus nouns, LLM generation, user submissions.
- Features: embedding, Zipf frequency, length, compound, POS.
- Labels: original terms = positives; random frequency-list words + manual rejects = negatives.
- Model: logistic regression / gradient boosting first. Extra heads: mode suitability, initial difficulty.
- **Active learning** review page: show most uncertain candidates, owner accepts/rejects, retrain.
- Clustering only for near-duplicate detection and topic diversity in draws.

## Roadmap
0. **Nix skeleton** – flake with dev shell, empty FastAPI app, checks, Docker image that serves a hello page. ← start here
1. **MVP** – playable turn flow, ~300 hand-curated new terms (seed file), play logging.
2. **Card import** – OCR + parser + review page; originals stored as training data only.
3. **Candidate pipeline** – sources, embeddings, classifier, active-learning review page.
4. **Ratings** – Glicko-2 updates, feedback buttons, level mapping with hysteresis.
5. **House rules & polish** – rule sets, teams, stats, PWA polish.

## Working agreements
- The owner wants to stay hands-on: propose a plan before larger changes, work in small reviewable steps,
  explain design choices briefly. Don't build ahead of the current roadmap step.
- Write tests for domain logic (rating updates, term drawing, rules).
- Keep this file up to date when a decision changes.