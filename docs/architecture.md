# Architecture

Pure-Python reactive [Marimo](https://marimo.io/) notebooks exported to a zero-install Pyodide WASM site and deployed to GitHub Pages via [`uv`](https://docs.astral.sh/uv/).

## System Overview

```mermaid
flowchart LR
    NB["notebooks/*.py (Marimo + PEP 723)"] --> CHECK["uv lock · ruff · uv check · marimo MW · unittest"]
    NB --> BUILD["scripts/build_site.py (parallel --single-file --execute)"]
    BUILD --> SITE["_site/ (~2.9 MiB · index.html + 5 pre-rendered WASM apps)"]
    SITE --> PAGES["GitHub Pages (deploy-pages.yml)"]
    NB --> ASSETS["scripts/generate_assets.py (1 Marimo server + 1 Chromium)"]
    ASSETS --> PNG["assets/*.png (2x README previews)"]
```

## Repository Layout

```text
machine-learning-notebook/
├── .github/workflows/deploy-pages.yml   # Lock, lint, typecheck, WASM export, and Pages deploy
├── assets/                              # High-DPI preview PNGs for README
├── docs/architecture.md                 # System architecture, CI/CD, and dev commands
├── notebooks/                           # Interactive Marimo ML labs (01–05)
├── scripts/
│   ├── build_site.py                    # Parallel single-file WASM exporter + verify_site()
│   └── generate_assets.py               # Single-server, single-Chromium preview capture
├── tests/test_smoke.py                  # Zero-dependency unittest smoke & integrity suite
├── .python-version                      # Pins Python 3.15
├── pyproject.toml                       # Dependencies, dev group, Ruff rules
└── uv.lock                              # Locked dependency graph
```

## Core Components

- **Interactive Notebooks ([`notebooks/`](../notebooks/)):**
  - Each file is standalone pure Python with inline PEP 723 `# /// script` metadata so `uvx marimo edit --sandbox ...` works without cloning into a project environment.
  - Shared imports, palettes, and helper functions live in `with app.setup:` / `@app.function`. Heavy and invariant fits are isolated behind `@functools.lru_cache`, and independent sub-labs render in separate reactive cells for snappy slider updates under Pyodide.
  - Runtime uses `numpy`, `scipy`, `scikit-learn`, and `plotly` without `pandas`, keeping Pyodide WASM bundles lean. Every notebook ends with an interactive `Reference` `marimo-table`.
- **Static WASM Site Builder ([`scripts/build_site.py`](../scripts/build_site.py)):**
  - Validates `NOTEBOOK_CATALOG` slugs (`^[a-z0-9_]+$`) and verifies exact parity against `notebooks/*.py` so no notebook drifts out of the landing page.
  - Exports all notebooks concurrently (`ThreadPoolExecutor`) with `marimo export html-wasm --single-file --execute --mode run --show-code --no-sandbox -f` into `_site/<slug>/index.html`, loading pinned Marimo frontend assets from jsDelivr CDN and embedding pre-rendered chart snapshots (~2.9 MiB total vs. 118 MiB duplicated bundles).
  - Renders `_site/index.html` using `html.escape`, a strict Content Security Policy (`default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none';`), and `.nojekyll`, then runs `verify_site()` to confirm links, `.nojekyll`, non-empty files, and `<marimo-wasm` markers.
- **Preview Asset Generator ([`scripts/generate_assets.py`](../scripts/generate_assets.py)):**
  - Reuses one `marimo run notebooks/` server (`/?file=<slug>.py`) and one headless Chromium CDP session (`websockets`, declared in `dev` deps) with strict readiness/target timeouts and `kill()` teardown fallback to capture the 5 high-DPI (`2×`) README screenshots in [`assets/`](../assets/).
- **Smoke Tests ([`tests/test_smoke.py`](../tests/test_smoke.py)):**
  - Verifies each notebook runs with zero warnings and emits a `Reference` `marimo-table`.
  - Ensures each notebook's PEP 723 `dependencies` match its AST-parsed third-party imports.
  - Tests `build_site` catalog parity, HTML escaping, slug/symlink path-traversal guards, `verify_site()` failure modes, `generate_assets.CAPTURE_SPECS` slug/anchor parity, notebook edge cases, `style_fig` auto-margins, and invariant cache reuse.

## CI/CD Pipeline

[`.github/workflows/deploy-pages.yml`](../.github/workflows/deploy-pages.yml) runs on pushes/PRs to `master` and manual dispatch:

1. Provisions Python `3.15` and locked packages with `uv sync --frozen`.
2. Runs `uv lock --check`, `ruff check`, `ruff format --check`, `uv check --frozen`, `marimo check --strict --select MB,MF,MR,MW`, and `unittest`.
3. Runs an advisory `uv audit --frozen` vulnerability check (`continue-on-error: true`).
4. Builds and verifies `_site/` via `uv run --frozen --no-dev python scripts/build_site.py`.
5. Uploads and deploys `_site/` to GitHub Pages on non-PR runs (requires **Settings → Pages → Build and deployment → Source: GitHub Actions**).

## Developer Commands

```bash
uv lock --check                                                            # Lockfile parity check
uv run --frozen ruff check . && uv run --frozen ruff format --check .      # Lint & formatting
uv check --frozen                                                          # Type checking (ty)
uv run --frozen marimo check --strict --select MB,MF,MR,MW notebooks/*.py  # Marimo DAG & WASM check
uv run --frozen python -m unittest discover -s tests -v                    # Smoke & integrity tests
uv audit --frozen                                                          # Dependency vulnerability audit
uv run --frozen --no-dev python scripts/build_site.py                      # Build & verify WASM site (_site/)
uv run --frozen python -m http.server -d _site                             # Preview built site locally
uv run --frozen python scripts/generate_assets.py                          # Regenerate README UI screenshots
```
