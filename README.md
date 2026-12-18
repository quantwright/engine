# QuantWright backtest engine

The HTTP service that runs QuantWright's backtests. It takes a trader's `backtesting.py` strategy class and the price bars to
run it on, runs it in a restricted Python sandbox, and returns the trades and statistics. It does not fetch market data: bars
arrive in the request. This repository is the engine only, not the QuantWright web app.

Licence: GNU AGPL v3 or later (`LICENSE`). It uses and modifies [backtesting.py](https://github.com/kernc/backtesting.py)
(AGPL-3.0); see `NOTICE` and `THIRD-PARTY-NOTICES`.

## How it is served

The image is built from the `Dockerfile` here (base image pinned by digest, Python packages installed from
`requirements.lock.txt` with hashes) and runs as one uvicorn worker on port 8000. The QuantWright app calls it over HTTPS.

- `GET /health` and `GET /source` are open.
- Every other endpoint (`/run`, `/compile`, `/diagnose`, `/tick`, `/analyze`, `/portfolio`, `/version`) needs
  `Authorization: Bearer <PYTHON_BACKTESTER_TOKEN>`. With no token set they answer 503, unless `PYTHON_BACKTESTER_DEV=1`
  (local development only). `/kernel/*` is off unless `QW_NOTEBOOK_KERNEL_ENABLED=1`.

## Getting the source (AGPL section 13)

`GET /source` answers with the licence and `sourceUrl`, and every response carries `Link: <sourceUrl>; rel="source"`.
`sourceUrl` is set by the operator in `QW_SIDECAR_SOURCE_URL` (a plain https address; placeholders are refused). If a running
copy sends none, ask its operator.

## Tags and deployed images

Each deployed image is tagged here as `engine-<sha8>-<digest12>`:

- `<sha8>`: the first 8 hex digits of the QuantWright app commit the image was built from. The image reports the full commit
  as `engine_git_sha` on `/version` (set from the `QW_ENGINE_GIT_SHA` build argument).
- `<digest12>`: the first 12 hex digits of the image's sha256 digest, reported as `image_digest` on `/version`.

A tag `engine-<sha8>` alone marks a tree prepared from that commit before any image of it was deployed. The tree under a tag is
the app's `python-backtester/` folder at that commit, without its tests (which are not in the image) and the hosting config,
plus these notice files.

## Run it yourself

```bash
docker build --build-arg QW_ENGINE_GIT_SHA=<commit> -t qw-engine .
docker run --rm -p 8000:8000 --read-only --tmpfs /tmp:size=64m --memory=2g --cpus=1.0 --cap-drop=ALL \
  -e PYTHON_BACKTESTER_TOKEN=<a long random secret> qw-engine
curl http://localhost:8000/health
```

The sandbox is defence in depth (AST checks, RestrictedPython, an import allowlist, a forked child with CPU limits and, on
Linux, a seccomp filter). Run it with the container limits above and a strong token.
