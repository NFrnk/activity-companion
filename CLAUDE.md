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
    Pipeline deps are added as each pipeline step needs them (OCR in step 1, ML in step 2).
  - `packages.app` – the app built with `buildPythonApplication`
  - `packages.dockerImage` – `dockerTools.streamLayeredImage` with only `packages.app`; non-root user,
    `/data` volume for the SQLite db, port 8000
  - `apps.default` – run the dev server (uvicorn with reload)
  - `apps.scan` – the card scanner (local web page, webcam via the browser); photos go to `data/scans/`
  - `checks` – ruff + pytest (`tests/app` in the app build, `tests/pipeline` with pipeline deps),
    so `nix flake check` is the CI gate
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

## Card scanning (pipeline/scanner)
- Every card front has six terms; the mode is fixed by row (top to bottom: zeichnen, erklären, pantomime,
  zeichnen, erklären, pantomime). Red-printed terms ("alle spielen") are ignored.
- Points are on the back only; cards are sorted into 3/4/5 piles and the points are set per pile in the
  scanner, so backs are not scanned.
- A small number below the first row's icon is the card id; it is believed to be unique – duplicates are
  flagged in the review, not rejected.
- Recognition: red border → warp to portrait → orientation (icon side, OCR fallback) → six white boxes →
  Tesseract per box. Cards may lie in any orientation. Every card is reviewed by the owner.
- Storage: files in `data/scans/` (`NNNN.jpg` photo, `.card.jpg`, `.ocr.json`, `NNNN.json` = confirmed card).
- Post-processing: the scanner's `/check` page lists unedited low-confidence terms, words unknown to
  wordfreq (compound-aware, `pipeline/scanner/wordcheck.py`), missing and duplicate card numbers. Fixes change
  only the confirmed text (`NNNN.json`, marked `checked`); photos and OCR results are kept. No silent
  autocorrection – generic spelling suggestions proved wrong for OCR errors.
- `python -m pipeline.scanner.evaluate` re-runs recognition on all confirmed scans and reports differences;
  run it after every recognition change.
- Recognition tests use private photos in `data/test-cards/` (`<name>.jpg` + `<name>.json`) and are
  skipped when absent.

## Playability pipeline (pipeline/candidates)
- Pool: `python -m pipeline.candidates.build` → `data/candidates.sqlite` from the kaikki.org wiktextract dump
  of de.wiktionary (`data/sources/`): base-form nouns, names (no first/last names) and phrases, without
  obsolete/rare/regional-only entries. Original terms stay in the pool with `original = 1` (training only).
- `python -m pipeline.candidates.embed` caches `multilingual-e5-base` embeddings in `data/embeddings/`;
  `python -m pipeline.candidates.classify --evaluate` cross-validates and writes the `scores` table.
- GPU (RTX 3060 Ti via WSL): CUDA programs need `LD_LIBRARY_PATH=/run/opengl-driver/lib`.
- Candidates: German frequency lists (`wordfreq`, Leipzig corpora), Wiktionary/OpenThesaurus nouns, LLM generation, user submissions.
- Features: embedding, Zipf frequency, length, compound, POS.
- Labels: original terms = positives; random frequency-list words + manual rejects = negatives.
- Option to compare: Jev (TypeSafe AI, proprietary zero-shot classification API). Never send original terms to it.
- Local LLM judge (`pipeline.candidates.judge`, Ollama in `nix develop .#gpu`, `gemma4:e4b-it-qat`; chosen over
  qwen3.5 4b/9b for speed at equal quality) rates how known/concrete a term is and its suitability per mode.
  Measured with `classify --rerank` on the top 5,000: it does **not** improve the top of the ranking
  (top10% 0.562 → 0.546), so it is not used. Retry only with a clearly better local model.
- Findings: the printed mode is learnable from embeddings (52 % vs 33 % chance); printed points are not
  (correlation ≈ 0.05), so initial difficulty comes from play, not from originals or the LLM.
- Model: logistic regression / gradient boosting first. Extra heads: mode suitability, initial difficulty.
- **Active learning** review page: show most uncertain candidates, owner accepts/rejects, retrain.
- Clustering only for near-duplicate detection and topic diversity in draws.

## Roadmap
0. **Nix skeleton** – flake with dev shell, empty FastAPI app, checks, Docker image that serves a hello page. ✓
1. **Card scanning** – interactive webcam scanner (fronts only, points per pile), OCR, review/correct each
   card; originals stored as training data only. ✓ (439 cards, 2,634 terms)
2. **Candidate pipeline** – Wiktionary and other sources, embeddings, classifier, active-learning review page.
   Goal: a large pool of approved new terms before any gameplay work. ← current
   The owner labels only ~50–200 candidates; approval beyond that is automatic (threshold from a measured
   precision estimate), and in-game "unspielbar" feedback removes what slips through.
3. **MVP** – playable turn flow from approved new terms, play logging.
4. **Ratings** – Glicko-2 updates, feedback buttons, level mapping with hysteresis.
5. **House rules & polish** – rule sets, teams, stats, PWA polish.

## Working agreements
- The owner wants to stay hands-on: propose a plan before larger changes, work in small reviewable steps,
  explain design choices briefly. Don't build ahead of the current roadmap step.
- Write tests for domain logic (rating updates, term drawing, rules).
- Keep this file up to date when a decision changes.
