"""
QuantWright Python backtester sidecar.

Executes AI-generated `backtesting.py` Strategy classes inside a restricted
Python namespace + process-level sandbox. Receives OHLCV + code, returns a
normalized BacktestResult matching `lib/backtester.ts:BacktestResult`.

Security posture (defense in depth):

  1. Parse-time AST scan — only `import` statements and a single `class`
     definition are permitted at module top level. No free-floating code.
  2. `RestrictedPython` compile pass with custom `_guarded_import` that
     allows only a short allowlist of modules.
  3. `RestrictedPython.safe_builtins` as the `__builtins__` for exec.
  4. 45-second request timeout (threading-based) + 60s container stop.
  5. Container runs with `--network=none`, `--read-only`, capped memory/cpu.

Expected deployment: behind an internal Docker network only.
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import json as _json_mod
import logging
import math
import multiprocessing
import operator
import os
import queue
import signal
import sys
import threading
import time
import traceback
import types
import zlib
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy
from backtesting.lib import crossover  # re-exported for strategy classes
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from RestrictedPython import compile_restricted, safe_builtins
from RestrictedPython.Guards import (
    guarded_iter_unpack_sequence,
    guarded_unpack_sequence,
    raise_,
    safer_getattr,
)

# One account across several symbols (/portfolio). Not importable by strategy
# code: it is not on ALLOWED_MODULES.
import portfolio as _portfolio
# Why a run took no trade, measured; and the same-bar shape, read. Not
# importable by strategy code either.
import entry_chain as _entry_chain
from qw_features import events as qw_events

log = logging.getLogger("qw-pybt")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI(title="QuantWright Python Backtester", version="0.1.0")

# ─── Request body size cap (defense in depth, before Pydantic parses) ──────
# Pydantic only enforces field limits AFTER the body is buffered + parsed; a
# huge body can pressure memory before that. Reject early on Content-Length.
# Our trusted caller (the Vercel app) always sets Content-Length; a chunked
# upload without it falls through to normal parsing. Default 64 MiB comfortably
# fits the largest legitimate /run payload: measured 2026-08-07, 300k OHLCV bars
# serialise to ≈47.7 MB (100k ≈ 15.9 MB), so the 250k-bar cap on RunRequest.ohlcv
# lands near 40 MB. NOTE this is a BYTE guard only — it is not what keeps the box
# alive. Peak RSS is ≈4× the body size once pydantic and pandas have it, so the
# row-count ceiling on RunRequest.ohlcv is the limit that actually matters.
_MAX_BODY_BYTES = int(
    os.environ.get("PYTHON_BACKTESTER_MAX_BODY_BYTES", str(64 * 1024 * 1024))
)


def _content_length_exceeds_limit(content_length: Optional[str]) -> bool:
    """True when a Content-Length header exceeds the configured cap.

    None / blank / non-numeric → False (let normal request parsing handle it).
    Reads the module-level `_MAX_BODY_BYTES` at call time so it stays testable.
    """
    if not content_length:
        return False
    try:
        return int(content_length) > _MAX_BODY_BYTES
    except ValueError:
        return False


@app.middleware("http")
async def _limit_body_size(request: Request, call_next):
    if _content_length_exceeds_limit(request.headers.get("content-length")):
        return JSONResponse(
            status_code=413,
            content={"ok": False, "error": f"request body too large (limit {_MAX_BODY_BYTES} bytes)"},
        )
    return await call_next(request)


# AGPL-3.0 section 13 (D187): a user who talks to this service over a network is offered its source. The URL comes from the deploy
# (QW_SIDECAR_SOURCE_URL), never from the code, so the repo holds no address that may not exist yet. A placeholder or a value that is
# not a plain https address names no source: it is refused (treated as unset), like _engine_build. Unset, the service still answers
# /source in plain words (below, after /version), sends no Link header, and logs one warning at start. It does not refuse to run.
_SOURCE_PLACEHOLDER_HOSTS = ("example.com", "example.org", "example.net", "localhost")
_SOURCE_PLACEHOLDER_WORDS = ("your", "placeholder", "changeme", "replace", "todo", "tbd", "xxx", "<", ">", "{", "}")


def _source_url() -> Optional[str]:
    from urllib.parse import urlsplit

    v = (os.environ.get("QW_SIDECAR_SOURCE_URL") or "").strip()
    if not v or any(c.isspace() or ord(c) < 32 or c in "\"'<>;," for c in v):
        return None
    if any(w in v.lower() for w in _SOURCE_PLACEHOLDER_WORDS):
        return None
    try:
        u = urlsplit(v)
        host = (u.hostname or "").lower()
    except ValueError:
        return None
    if u.scheme != "https" or "." not in host or u.username or u.password:
        return None
    if host.endswith((".invalid", ".test", ".example", ".local", ".localhost")):
        return None
    if any(host == h or host.endswith("." + h) for h in _SOURCE_PLACEHOLDER_HOSTS):
        return None
    return v


if not _source_url():
    log.warning("QW_SIDECAR_SOURCE_URL is unset or not a real https address: this service sends no source link (AGPL-3.0 s.13).")


@app.middleware("http")
async def _source_link_header(request: Request, call_next):
    response = await call_next(request)
    url = _source_url()
    if url:
        response.headers["Link"] = f'<{url}>; rel="source"'
    return response


# ─── Gzip request bodies (large /run payloads) ──────────────────────────────
# OHLCV JSON gzips ~7×: a 300k-bar /run body is ~43MB raw but ~6MB on the
# wire. The Node caller compresses bodies > 1MB (lib/pythonBacktester.ts) and
# sets `Content-Encoding: gzip`; this middleware transparently decompresses.
# Registered with add_middleware AFTER the decorator above → runs OUTERMOST,
# so the rewritten (decompressed) Content-Length still flows through
# _limit_body_size — the 64MB parse ceiling applies to the DECOMPRESSED size,
# and _gunzip_capped bounds expansion during inflation (zip-bomb guard).


def _gunzip_capped(data: bytes, cap: int) -> bytes:
    """Gunzip `data`, raising ValueError if the output would exceed `cap`.

    zlib.error (corrupt/not-gzip input) propagates to the caller.
    """
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out = d.decompress(data, cap + 1)
    if len(out) > cap:
        raise ValueError(f"decompressed body exceeds limit ({cap} bytes)")
    return out


async def _asgi_json_response(send, status: int, payload: dict, extra_headers: Optional[list] = None) -> None:
    body = _json_mod.dumps(payload).encode("utf-8")
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            *(extra_headers or []),
        ],
    })
    await send({"type": "http.response.body", "body": body})


class _GzipRequestMiddleware:
    """Pure-ASGI middleware: inflate `Content-Encoding: gzip` request bodies."""

    def __init__(self, app):  # noqa: ANN001 — ASGI app callable
        self.app = app

    async def __call__(self, scope, receive, send):  # noqa: ANN001
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        enc = next(
            (v for k, v in scope.get("headers", []) if k.lower() == b"content-encoding"),
            b"",
        )
        if enc.strip().lower() != b"gzip":
            await self.app(scope, receive, send)
            return

        chunks: list = []
        while True:
            msg = await receive()
            if msg["type"] != "http.request":
                await self.app(scope, receive, send)
                return
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body"):
                break
        try:
            body = _gunzip_capped(b"".join(chunks), _MAX_BODY_BYTES)
        except ValueError:
            await _asgi_json_response(
                send, 413,
                {"ok": False, "error": f"request body too large (limit {_MAX_BODY_BYTES} bytes)"},
            )
            return
        except zlib.error:
            await _asgi_json_response(
                send, 400, {"ok": False, "error": "invalid gzip request body"},
            )
            return

        # Strip the encoding header and advertise the decompressed length so
        # downstream parsing (and the size-cap middleware) see plain JSON.
        headers = [
            (k, v)
            for k, v in scope["headers"]
            if k.lower() not in (b"content-encoding", b"content-length")
        ]
        headers.append((b"content-length", str(len(body)).encode("ascii")))
        new_scope = dict(scope)
        new_scope["headers"] = headers

        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}

        await self.app(new_scope, replay, send)


app.add_middleware(_GzipRequestMiddleware)


# ─── Admission: at most N heavy requests in flight in this process ──────────
# fly.toml's `hard_limit = 3` is what stops a 4th run reaching this machine in
# production, and it is sized from measured memory (3 concurrent ≈ 1.7GB of
# 2GB). This is the same limit, held by the process itself, so that:
#   • the limit survives a fly.toml edit, a second process, or traffic that
#     does not come through Fly's proxy (a local run, a load test);
#   • "full" is a definite answer — HTTP 503 `{"ok": false, "busy": true}` with
#     Retry-After — that the app waits in line on (lib/pythonBacktester.ts
#     postToEngine), instead of a 4th run squeezing in and every run slowing
#     down until they all time out (measured locally: 20 at once on one process
#     stopped it accepting connections at all).
# Decided BEFORE the body is parsed and before anything runs, so a refused
# request cost nothing and sending it again cannot run it twice. The body is
# drained (not parsed) first: answering mid-upload makes some clients see a
# reset connection instead of the 503. Registered last → runs OUTERMOST, ahead
# of gunzip. Counted on the event loop (one thread), so a plain int is enough.
# (/tick is the paper loop's, whose client has no wait; it stays outside.)
_HEAVY_PATHS = frozenset({"/run", "/diagnose", "/portfolio"})
# The bars past which a run is not run a second time to read its entry conditions (RunRequest.traceBars).
TRACE_MAX_FRAME_BARS = 60_000
_MAX_INFLIGHT_RUNS = max(1, int(os.environ.get("QW_MAX_INFLIGHT_RUNS", "3") or "3"))
_BUSY_RETRY_AFTER_S = 2
_inflight_runs = 0


class _AdmissionMiddleware:
    def __init__(self, app):  # noqa: ANN001 — ASGI app callable
        self.app = app

    async def __call__(self, scope, receive, send):  # noqa: ANN001
        global _inflight_runs
        if scope["type"] != "http" or scope.get("method") != "POST" or scope.get("path") not in _HEAVY_PATHS:
            await self.app(scope, receive, send)
            return
        # A request without the token takes no slot: the endpoint answers it 401
        # and it must not be able to keep a paying run out.
        if _AUTH_TOKEN:
            auth = next((v for k, v in scope.get("headers", []) if k == b"authorization"), b"")
            if not hmac.compare_digest(auth.strip(), f"Bearer {_AUTH_TOKEN}".encode("utf-8")):
                await self.app(scope, receive, send)
                return
        if _inflight_runs >= _MAX_INFLIGHT_RUNS:
            while True:
                msg = await receive()
                if msg["type"] != "http.request" or not msg.get("more_body"):
                    break
            log.info("busy: refused %s with %d runs in flight", scope.get("path"), _inflight_runs)
            await _asgi_json_response(
                send, 503,
                {
                    "ok": False,
                    "busy": True,
                    "error": f"engine busy: {_inflight_runs} runs in flight (limit {_MAX_INFLIGHT_RUNS}); nothing was run",
                    "retryAfterSeconds": _BUSY_RETRY_AFTER_S,
                },
                extra_headers=[(b"retry-after", str(_BUSY_RETRY_AFTER_S).encode("ascii"))],
            )
            return
        _inflight_runs += 1
        try:
            await self.app(scope, receive, send)
        finally:
            _inflight_runs -= 1


app.add_middleware(_AdmissionMiddleware)


# ─── Security: shared-secret bearer-token auth ─────────────────────────────
#
# Anyone who can reach this sidecar can run arbitrary (sandboxed) Python, so
# the code-execution endpoints (/run, /kernel/exec, /kernel/reset) require an
# `Authorization: Bearer <token>` header matching PYTHON_BACKTESTER_TOKEN.
# /health stays unauthenticated so orchestrators can probe liveness.
#
# Fail-closed default: if PYTHON_BACKTESTER_TOKEN is unset, every protected
# endpoint returns 503 — the sidecar will NOT silently run unauthenticated.
# The ONLY escape hatch is an explicit PYTHON_BACKTESTER_DEV=1, which logs a
# loud warning and leaves the endpoints open for local development.
_AUTH_TOKEN = os.environ.get("PYTHON_BACKTESTER_TOKEN", "").strip()
_DEV_OPEN = os.environ.get("PYTHON_BACKTESTER_DEV", "").strip() == "1"

# Notebook kernel (`/kernel/exec`, `/kernel/reset`) is OFF by default. It is the
# only endpoint that runs user code in a *persistent, cross-call* namespace keyed
# solely by a client-supplied sessionId (`_kernel_sessions`), with no per-user
# binding — so it must not be exposed multi-tenant. Turn it on only behind a
# caller that enforces authenticated, per-user session isolation. Mirrors the
# app's paper-trading dark-by-default flag.
_NOTEBOOK_KERNEL_ENABLED = os.environ.get("QW_NOTEBOOK_KERNEL_ENABLED", "").strip() == "1"

if not _AUTH_TOKEN:
    if _DEV_OPEN:
        log.warning(
            "PYTHON_BACKTESTER_TOKEN is unset and PYTHON_BACKTESTER_DEV=1 — "
            "code-execution endpoints are OPEN. Never do this in production."
        )
    else:
        log.error(
            "PYTHON_BACKTESTER_TOKEN is unset. Code-execution endpoints are "
            "LOCKED (503). Set the token, or PYTHON_BACKTESTER_DEV=1 for local dev."
        )


def require_token(authorization: Optional[str] = Header(default=None)) -> None:
    """FastAPI dependency: enforce the shared-secret bearer token.

    - Token set   → require a matching `Authorization: Bearer <token>`.
    - Token unset → 503 (locked) unless PYTHON_BACKTESTER_DEV=1 (open).
    """
    if not _AUTH_TOKEN:
        if _DEV_OPEN:
            return
        raise HTTPException(
            status_code=503,
            detail="sidecar misconfigured: PYTHON_BACKTESTER_TOKEN is not set",
        )
    expected = f"Bearer {_AUTH_TOKEN}"
    if not authorization or not hmac.compare_digest(authorization.strip(), expected):
        raise HTTPException(status_code=401, detail="missing or invalid bearer token")


def require_kernel_enabled() -> None:
    """FastAPI dependency: the notebook kernel endpoints are disabled unless
    QW_NOTEBOOK_KERNEL_ENABLED=1. Returns 404 (not 403) when off so a disabled
    deploy doesn't advertise the endpoint's existence."""
    if not _NOTEBOOK_KERNEL_ENABLED:
        raise HTTPException(status_code=404, detail="Not found")


# ─── Per-IP rate limit (defense in depth on top of the bearer token) ───────
# If the token ever leaks, the sidecar is the only attacker-facing surface
# with code execution + 45s CPU budget — without a per-IP cap, a single
# leak becomes an unbounded Fly bill. Sliding 60-second windows, in-memory.
# Sensitive routes pick their own cap (e.g. /run is heavier than /kernel/exec).
#
# THREE THINGS THIS IS NOT, all of which it was previously mistaken for:
#
#  1. It is not a per-USER control. `_client_ip` reads `fly-client-ip`, which
#     for traffic from the Vercel app is Vercel's EGRESS IP — so the whole user
#     base collapses into one bucket. At the old cap of 10/min that meant the
#     eleventh legitimate backtest in a minute, from any user, got a 429 the
#     app could only render as "engine temporarily unavailable". Per-user
#     fairness lives in checkChatStreamQuota (lib/rateLimit.ts): Postgres-backed,
#     keyed on userId, durable across restarts.
#  2. It is not a capacity control. That is `hard_limit` in fly.toml, which
#     sheds with a 503 at the proxy before a request ever reaches this process.
#  3. It is not a durable quota. The buckets are process-local, so a machine
#     stop resets every counter — and under Fly scale-to-zero that is now
#     routine rather than rare. Treat it as a burst limiter, nothing more.
#
# What remains, and the only thing it should be sized for: bounding the blast
# radius of a leaked bearer token against direct abuse of this host.
_RATE_LIMIT_LOCK = threading.Lock()
_RATE_LIMIT_BUCKETS: Dict[str, List[float]] = {}
_RATE_LIMIT_WINDOW = 60.0  # seconds


def _client_ip(req: Request) -> str:
    """Source IP for rate limiting. Trust ONLY Fly's edge header (Fly owns the
    edge and sets it); otherwise use the real socket peer. We deliberately do
    NOT fall back to client-controlled `X-Forwarded-For` — an attacker could
    rotate it per request to get a fresh rate-limit bucket and defeat the cap."""
    fly = (req.headers.get("fly-client-ip") or "").strip()
    if fly:
        return fly
    return req.client.host if req.client else "unknown"


def _rate_limit_check(req: Request, route: str, max_per_minute: int) -> None:
    """Sliding-window cap of `max_per_minute` requests per (route, ip)."""
    ip = _client_ip(req)
    key = f"{route}:{ip}"
    now = time.monotonic()
    cutoff = now - _RATE_LIMIT_WINDOW
    with _RATE_LIMIT_LOCK:
        bucket = _RATE_LIMIT_BUCKETS.setdefault(key, [])
        # Drop timestamps outside the window.
        i = 0
        while i < len(bucket) and bucket[i] < cutoff:
            i += 1
        if i > 0:
            del bucket[:i]
        if len(bucket) >= max_per_minute:
            retry_after = max(1, int(_RATE_LIMIT_WINDOW - (now - bucket[0])))
            raise HTTPException(
                status_code=429,
                detail=f"rate limit exceeded on {route} ({max_per_minute}/min). retry in ~{retry_after}s",
                # Refused before any work: the app waits this long and sends it again.
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)


# ─── Security: module import allowlist ─────────────────────────────────────
# Strategy classes may only import from these modules. Anything else is a
# hard rejection at compile time via the custom _guarded_import hook.
ALLOWED_MODULES = frozenset({
    "numpy", "numpy.random",
    "pandas",
    "math",
    "backtesting", "backtesting.lib", "backtesting.test",
    "ta", "ta.trend", "ta.momentum", "ta.volatility", "ta.volume", "ta.others",
    # RE-2: in-process feature library importable from notebook cells +
    # strategy classes. See python-backtester/qw_features/.
    "qw_features", "qw_features.technical", "qw_features.regime",
    "qw_features.ict", "qw_features.mtf", "qw_features.volume",
    # Pine's built-ins, as Pine computes them, for translated Pine scripts.
    "qw_features.pine",
    # A stop or target as a distance from the fill (engine v10, `_fill_anchored_strategy`).
    "qw_features.orders",
    # Release dates from official records, sent with the run (`RunRequest.events`).
    "qw_features.events",
})


def _guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
    """Import hook — permits only modules in ALLOWED_MODULES."""
    top = name.split(".")[0]
    if name in ALLOWED_MODULES or top in ALLOWED_MODULES:
        return __import__(name, *args, **kwargs)
    raise ImportError(f"import '{name}' is not permitted in the sandbox")


def _assert_import_allowed(module: Optional[str]) -> None:
    """Reject an imported module that is not in ALLOWED_MODULES.

    Mirrors the runtime `_guarded_import` check but at parse time, so the AST
    guard is independently sound: even if the RestrictedPython compile pass or
    the guarded-import exec hook regressed, an `import os` / `import socket` /
    `from subprocess import run` would still be rejected here. `module` is None
    for relative imports (`from . import x`), which we reject outright since
    strategy code has no package context.
    """
    if not module:
        raise ValueError("relative imports are not permitted in the sandbox")
    top = module.split(".")[0]
    if module in ALLOWED_MODULES or top in ALLOWED_MODULES:
        return
    raise ValueError(f"import '{module}' is not permitted in the sandbox")


def _validate_ta_attributes(tree: ast.Module) -> None:
    """Reject calls to `ta.<x>` that don't exist in the installed `ta` package.

    The Pine→Python footgun (the recurring "'NoneType' object is not callable"
    class): AI code reaches for Pine names — ta.bb, ta.stdev, ta.sma, ta.ema,
    ta.rsi, ta.macd, ta.atr, ta.wma … — which are NOT top-level in Python's `ta`
    (they live under ta.volatility / ta.momentum / ta.trend / ta.volume). The
    attribute is missing and dies at RUNTIME mid-backtest. Resolve every
    `ta.<attr>` and `ta.<mod>.<attr>` against the real package here, before
    compile/run, and reject unknown symbols with a precise, fixable message.

    Conservative: only flags names that genuinely don't exist (any real
    attribute — function, class, constant — passes), and only the literal
    identifier `ta` (an aliased import falls through to the runtime path, no
    regression). No-op if `ta` can't be imported (the import guard handles that).
    """
    try:
        import importlib
        ta_mod = importlib.import_module("ta")
    except Exception:
        return

    NS_HINT = (
        "Python's `ta` is namespaced: use ta.volatility.bollinger_hband/_lband/_mavg, "
        "ta.momentum.rsi, ta.trend.sma_indicator/ema_indicator, "
        "ta.volatility.average_true_range — not the Pine top-level names."
    )
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        val = node.value
        # ta.<attr>  (e.g. ta.bb, ta.stdev — or the valid ta.volatility submodule)
        if isinstance(val, ast.Name) and val.id == "ta":
            if not hasattr(ta_mod, node.attr):
                raise ValueError(
                    f"ta.{node.attr} does not exist in the `ta` library (that's a "
                    f"Pine name). {NS_HINT}"
                )
        # ta.<mod>.<attr>  (e.g. ta.volatility.bollinger_hband)
        elif (
            isinstance(val, ast.Attribute)
            and isinstance(val.value, ast.Name)
            and val.value.id == "ta"
        ):
            submod = getattr(ta_mod, val.attr, None)
            if submod is None:
                raise ValueError(
                    f"ta.{val.attr} is not a submodule of `ta` (valid: trend, "
                    f"momentum, volatility, volume, others). {NS_HINT}"
                )
            if not hasattr(submod, node.attr):
                raise ValueError(
                    f"ta.{val.attr}.{node.attr} does not exist — check the "
                    f"ta.{val.attr} submodule for the correct function name."
                )


# Names that must never appear in ANY sandboxed user code (strategy, notebook,
# or analysis). getattr/setattr/delattr/vars are included because the classic
# RestrictedPython escape fetches a dunder by runtime string —
# getattr(o, '__subclasses__') — to walk the type tree to __import__, dodging
# the literal-dunder AST check. The sandbox also no longer exposes the real
# getattr (see _build_sandbox_globals); this AST gate is the second layer.
_FORBIDDEN_SANDBOX_NAMES = frozenset({
    "eval", "exec", "compile", "open", "__import__", "globals", "locals",
    "getattr", "setattr", "delattr", "vars",
})

# I/O + eval sinks reachable as METHODS on otherwise-allowed modules
# (pandas/numpy are trusted wholesale in ALLOWED_MODULES). The import + dunder
# gates never inspect method calls, so `pd.read_csv('/etc/passwd')` (arbitrary
# file read), `pd.read_csv('http://…')` (SSRF), and `pd.read_pickle(…)`
# (pickle → RCE) all slip through. Reject any attribute whose name is one of
# these, regardless of receiver — legitimate strategy/feature code uses only
# compute methods (rolling, ewm, shift, where, fillna, …), never these. Match
# is by exact attribute name, so unrelated identifiers (e.g. `spread`) are
# unaffected. `.apply`/`.map`/`.agg` stay allowed: the callable they take is
# part of the strategy AST and is itself walked by this same guard.
_FORBIDDEN_IO_METHODS = frozenset({
    # pandas readers
    "read_csv", "read_table", "read_fwf", "read_json", "read_html", "read_xml",
    "read_excel", "read_parquet", "read_feather", "read_orc", "read_hdf",
    "read_pickle", "read_sql", "read_sql_query", "read_sql_table", "read_stata",
    "read_sas", "read_spss", "read_gbq", "read_clipboard",
    # pandas writers
    "to_csv", "to_json", "to_pickle", "to_parquet", "to_feather", "to_hdf",
    "to_excel", "to_sql", "to_gbq", "to_stata", "to_clipboard",
    # numpy file I/O
    "fromfile", "tofile", "memmap", "save", "savez", "savez_compressed",
    "load", "loadtxt", "savetxt", "genfromtxt", "fromregex", "frombuffer",
    # pickle / serialization write sinks (ndarray.dump writes a pickle to a
    # path; dumps returns pickle bytes) + file-backed objects. The 2026-07-23
    # RE-AUDIT proved to_html/to_latex/to_string(buf=)/ndarray.dump wrote real
    # files — an enumerate-writers denylist is inherently leaky, so the `to_*`
    # family below is handled by an ALLOWLIST instead of listing every writer.
    "dump", "dumps", "DataSource", "ExcelFile", "ExcelWriter", "HDFStore",
    # arbitrary-expression sinks (pandas)
    "eval", "query", "pipe",
})

# The `to_*` method family spans BOTH safe in-memory converters (to_numpy,
# to_dict, …) and file/clipboard/db WRITE sinks (to_csv, to_html, to_latex,
# to_string(buf=), to_xml, to_markdown, to_excel, …). Enumerating the writers
# is leaky (the re-audit slipped through to_html/to_latex/to_string), so we
# invert it: ANY attribute named `to_*` is REJECTED unless it is one of these
# known pure-in-memory converters. Legit strategy/feature code only ever uses
# to_numpy / to_datetime (verified across qw_features + codegen prompts).
_SAFE_TO_METHODS = frozenset({
    "to_numpy", "to_numeric", "to_datetime", "to_timedelta", "to_dict", "to_list",
    "to_frame", "to_series", "to_records", "to_period", "to_timestamp",
    "to_pydatetime", "to_pytimedelta", "to_flat_index", "to_julian_date",
    "to_offset", "to_coo",
})


# Attribute NAMES that reach a foreign stdlib module or a process/file primitive
# by plain (non-dunder) traversal off an allowlisted module. The 2026-07-23
# INDEPENDENT re-audit proved `pd.compat.os.popen(...)` = RCE and
# `pd.io.common.get_handle(...)` = file open — no `import`, no dunder, no name in
# the sink list. pandas/numpy internally import os/sys/etc, so their submodule
# attributes ARE the real modules. Block the hop names at parse time; the
# runtime `_sandbox_getattr` module-type guard is the structural backstop.
_FORBIDDEN_ATTR_NAMES = frozenset({
    # foreign stdlib modules reachable as attributes (…compat.os, …compat.sys)
    "os", "sys", "subprocess", "socket", "compat", "importlib", "ctypes",
    "builtins", "posix", "nt", "shutil", "pathlib", "platform", "io",
    # process / shell primitives
    "popen", "system", "spawn", "spawnv", "spawnl", "fork", "execv", "execl",
    "execve", "getruntime",
    # pandas/numpy INTERNAL file-open / lib-load helpers (functions, not modules
    # — the module-type guard can't see these, so name them). NOTE: this list is
    # necessarily incomplete; see the sandbox header — the in-process guard is
    # defense-in-depth, not a boundary.
    "get_handle", "_get_handle", "urlopen", "DataSource",
    "ctypeslib", "load_library", "ctypes", "cdll", "CDLL", "windll",
})


def _forbidden_io_attr(attr: str) -> bool:
    """True if `attr` is an I/O / serialization sink OR a module-hop /
    process primitive that must not be reachable from sandboxed code. Shared by
    ALL three AST gates (strategy, notebook, analysis) so they can't drift apart.
    Rules: (1) explicit denylist of read/write/eval sinks; (2) the `to_*` writer
    family via a safe-allowlist; (3) the module-hop / process attribute names."""
    return (
        attr in _FORBIDDEN_IO_METHODS
        or attr in _FORBIDDEN_ATTR_NAMES
        or (attr.startswith("to_") and attr not in _SAFE_TO_METHODS)
    )


# Package roots whose (sub)modules may be reached by attribute traversal inside
# sandboxed code — numpy.random, pandas.<x>, etc. Anything landing on a module
# OUTSIDE these roots (the real `os`, `subprocess`, `socket`, …) is refused at
# runtime by `_sandbox_getattr`, closing the whole `pd.compat.os`-style class in
# one rule rather than by enumerating every path to `os`.
_ALLOWED_MODULE_ROOTS = frozenset({
    "numpy", "pandas", "math", "backtesting", "ta", "qw_features",
})


def _sandbox_getattr(obj: Any, name: str, default: Any = raise_) -> Any:
    """Guarded attribute access for sandboxed code. Applies RestrictedPython's
    underscore/dunder rejection (safer_getattr) AND refuses to resolve to a
    module object outside `_ALLOWED_MODULE_ROOTS` — so `pd.compat.os` (the real
    `os` module → popen/open/environ = RCE) is blocked at the `.os` hop while
    legitimate `np.random.*` still works. Defense-in-depth only: it is NOT a
    security boundary on its own (see the sandbox header) — an OS-level jail is.

    A missing attribute RAISES, as it does outside the sandbox. The default was
    None, and every `obj.attr` in sandboxed code compiles to a two-argument call
    here, so a missing attribute read as None. ROUND 80 (P4): `.to_numpy()` on
    the numpy array an Index comparison returns became `None()`, and the trader
    saw "'NoneType' object is not callable" twice, naming nothing; the repair
    round failed on it both times. Over 722 stored runs that succeeded, 4 read a
    missing attribute, and each silently changed the strategy (`trade.is_open`
    as None skipped the block that set the stop)."""
    val = safer_getattr(obj, name, default)
    if isinstance(val, types.ModuleType):
        root = (getattr(val, "__name__", "") or "").split(".")[0]
        if root not in _ALLOWED_MODULE_ROOTS:
            raise ValueError(
                f"access to module '{getattr(val, '__name__', '?')}' is not permitted in the sandbox"
            )
    return val

# Absolute paths to scrub from any traceback returned to a caller — a strategy
# runtime error must not leak the server's abs path / OS username / venv layout.
_SIDECAR_DIR = os.path.dirname(os.path.abspath(__file__))
_HOME_DIR = os.path.expanduser("~")


def _select_trace_frames(lines: List[str], tail: int = 5, max_lines: int = 14) -> List[str]:
    """
    The traceback lines worth sending back, newest-relevant first.

    A plain tail is wrong when the exception is raised deep in a library: the
    last five lines are all numpy or pandas, and the frame naming the generated
    strategy — the only one anyone can act on — is above them. This keeps the
    tail AND every `<user_strategy>` frame (with its source line), which is what
    the repair round needs to locate a fix.

    Bounded by `max_lines` so a deep recursion cannot return a wall of text.
    """
    if not lines:
        return []
    user_idx = [
        i for i, ln in enumerate(lines)
        if "<user_strategy>" in ln or "user_strategy" in ln
    ]
    keep = set(range(max(0, len(lines) - tail), len(lines)))
    for i in user_idx:
        keep.add(i)
        # The source line printed under a `File "..."` frame.
        if i + 1 < len(lines):
            keep.add(i + 1)
    ordered = [lines[i] for i in sorted(keep)]
    if len(ordered) <= max_lines:
        return ordered
    # Too long: prefer the user frames, then fill from the tail.
    user_lines = [lines[i] for i in sorted(k for k in keep if k in set(user_idx) | {j + 1 for j in user_idx})]
    room = max(0, max_lines - len(user_lines))
    return (user_lines + ordered[-room:]) if room else user_lines[:max_lines]


def _strategy_line(exc: BaseException) -> Optional[int]:
    """The line of the strategy's own code the exception came from (its
    innermost `<user_strategy>` frame), or None when no frame is the strategy's."""
    line = getattr(exc, "strategy_line", None)
    for frame in traceback.extract_tb(exc.__traceback__):
        if frame.filename == "<user_strategy>":
            line = frame.lineno
    return line


def _where_in_strategy(code: str, line: Optional[int]) -> str:
    """' — at line N of the strategy code: <that line>', or '' when unknown.

    ROUND 80 (P4): the trader saw "Strategy execution failed: 'NoneType' object
    is not callable" twice, and nothing said which line of their strategy it was.
    """
    lines = code.splitlines()
    if not line or line < 1 or line > len(lines):
        return ""
    src = lines[line - 1].strip()
    if len(src) > 160:
        src = src[:157] + "..."
    return f" — at line {line} of the strategy code: {src}"


def _scrub_trace(lines: List[str]) -> List[str]:
    """Relativize absolute filesystem paths in traceback lines: our own files
    become `<sidecar>/…`, the user home becomes `~/…`. Keeps the useful
    file/line/function context while dropping the machine-identifying prefix."""
    out: List[str] = []
    for ln in lines:
        ln = ln.replace(_SIDECAR_DIR, "<sidecar>")
        if _HOME_DIR and _HOME_DIR not in ("", "/"):
            ln = ln.replace(_HOME_DIR, "~")
        out.append(ln)
    return out


def _plain_reference(node: ast.AST) -> bool:
    """A bare name, or attributes on one (`self`, `self.state`): reading it twice has no side effect."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return isinstance(node, ast.Name)


class _AttributeAugAssignToAssign(ast.NodeTransformer):
    """
    `obj.attr OP= value` -> `obj.attr = obj.attr OP value`, for attribute targets only.

    ROUND 91 (P2, HIGH): a plain backtesting.py file was refused twice with
    "Restricted compile failed: Line 24: Augmented assignment of attributes is
    not allowed." Line 24 was `self.bars_held += 1`. RestrictedPython rejects
    the augmented form on an attribute and accepts the spelled-out one, which
    goes through the very same guards (`_getattr_` on the read, `_write_` on the
    store). So the policy is unchanged: the code is transformed into a form the
    policy already allows, and nothing the policy refuses becomes reachable.

    Same semantics as the sandbox gives a NAME: `n += 1` already compiles to
    `_inplacevar_('+=', n, 1)`, which applies `operator.add` (a new object, not
    an in-place update) — see `_inplace_op`. Only a target whose object is a
    plain reference is rewritten, so evaluating it twice cannot run anything
    twice; any other target (`f().x += 1`, `self.a[i].x += 1`) is left for the
    restricted compile to refuse as before.
    """

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        target = node.target
        if not isinstance(target, ast.Attribute) or not _plain_reference(target.value):
            return node
        read = ast.Attribute(value=_as_load(target.value), attr=target.attr, ctx=ast.Load())
        assign = ast.Assign(targets=[target], value=ast.BinOp(left=read, op=node.op, right=node.value))
        return ast.fix_missing_locations(ast.copy_location(assign, node))


def _as_load(node: ast.AST) -> ast.AST:
    """A copy of a plain reference with every context set to Load."""
    if isinstance(node, ast.Attribute):
        return ast.copy_location(ast.Attribute(value=_as_load(node.value), attr=node.attr, ctx=ast.Load()), node)
    assert isinstance(node, ast.Name)
    return ast.copy_location(ast.Name(id=node.id, ctx=ast.Load()), node)


def _compile_strategy(code: str, filename: str = "<user_strategy>"):
    """
    The restricted compile every strategy endpoint uses: the trader's source,
    with attribute augmented assignments spelled out (above), compiled by
    RestrictedPython under its unchanged policy. Line numbers are the source's.
    """
    return _compile_strategy_tree(ast.parse(code, filename=filename, mode="exec"), filename)


def _compile_strategy_tree(tree: ast.Module, filename: str = "<user_strategy>"):
    """`_compile_strategy` from a parsed tree — the zero-entry diagnosis
    (entry_chain.py) compiles the trader's tree with its `if` tests counted,
    through the same restricted policy, keeping the source's line numbers."""
    tree = _AttributeAugAssignToAssign().visit(tree)
    return compile_restricted(tree, filename=filename, mode="exec")


def _ast_safety_check(code: str) -> None:
    """
    Parse-time guard: module body may contain only:
      - import / from-import statements (restricted to ALLOWED_MODULES)
      - class definitions
      - assignments (for module-level constants from `input`-style configs)

    Anything else (top-level calls, exec, open, __import__ etc.) is rejected.
    """
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                _assert_import_allowed(alias.name)
            continue
        if isinstance(node, ast.ImportFrom):
            # `node.module` is None for `from . import x` (relative import).
            _assert_import_allowed(node.module)
            continue
        if isinstance(node, ast.ClassDef) and node.decorator_list:
            raise ValueError(
                "top-level decorated ClassDef is not permitted; a decorator is an "
                "arbitrary call at import time"
            )
        if isinstance(node, (ast.ClassDef, ast.Assign, ast.AnnAssign)):
            continue
        # A module-level helper (`def sma(series, n): ...`) is idiomatic
        # backtesting.py and is compiled by RestrictedPython exactly like a
        # method — persona round 5 (P2): a pandas-only strategy with three
        # pure helpers was refused here and rewritten by the repair round.
        # Async defs, decorators and lambdas-as-statements stay out.
        if isinstance(node, ast.FunctionDef) and not node.decorator_list:
            continue
        # A module docstring is an `Expr` whose value is a string constant; it
        # executes nothing. Round 28 (P2): an engineer's file was rejected here
        # for its docstring, and the repair round then deleted a helper,
        # renamed the class and changed return types — none of which the
        # rejection asked for.
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        raise ValueError(
            f"top-level {type(node).__name__} is not permitted; "
            f"strategy code must contain only imports, plain helper functions, "
            f"assignments and a single Strategy class"
        )

    # `__import__('pandas')` gets its own message, naming the module and the fix.
    #
    # The generic "use of '__import__' is not permitted" says what is banned and
    # not what to do, and the production repair round has only that string to
    # work from. Measured twice: a generated strategy imported numpy correctly
    # at the top, then reached for `__import__('pandas')` mid-function because
    # it had never imported pandas — 1 in 57 on two consecutive corpus runs,
    # unchanged by adding the rule to the skill. So the rejection now carries
    # the remedy instead of only the prohibition.
    _ALIAS = {"numpy": "np", "pandas": "pd"}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "__import__"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            mod = node.args[0].value
            root = mod.split(".")[0]
            if root not in ALLOWED_MODULES:
                # Never advise importing something the allowlist would reject
                # anyway — that just trades one rejection for another.
                raise ValueError(
                    f"use of __import__('{mod}') is not permitted in the sandbox, "
                    f"and '{mod}' is not on the import allowlist either. Available: "
                    f"{', '.join(sorted(ALLOWED_MODULES))}"
                )
            alias = _ALIAS.get(mod)
            how = f"import {mod} as {alias}" if alias else f"import {mod}"
            use = f"{alias}." if alias else f"{mod}."
            raise ValueError(
                f"use of __import__('{mod}') is not permitted in the sandbox — "
                f"put `{how}` at the top of the file with the other imports and "
                f"use `{use}` here instead"
            )

    # Deny-list of names anywhere in the AST (shared with the notebook + analysis
    # gates via _FORBIDDEN_SANDBOX_NAMES so the three gates can't drift apart).
    forbidden_names = _FORBIDDEN_SANDBOX_NAMES
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden_names:
            raise ValueError(f"use of '{node.id}' is not permitted in the sandbox")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            # Block dunder attribute access (e.g. cls.__subclasses__()).
            if node.attr not in {"__init__", "__class__"}:
                raise ValueError(f"dunder attribute access '{node.attr}' is not permitted")
        # Block I/O + eval sinks reachable as methods on allowed modules
        # (pd.read_csv / pd.read_pickle / np.fromfile / df.eval / df.query …).
        # This is the third layer: even though pandas/numpy import cleanly, their
        # file/network/deserialize methods must not be callable from user code.
        if isinstance(node, ast.Attribute) and _forbidden_io_attr(node.attr):
            raise ValueError(f"method '{node.attr}' is not permitted in the sandbox")

    # Reject Pine-name `ta.*` calls that don't exist in Python's `ta` (would
    # resolve to None and crash mid-run). Reuses the already-parsed tree.
    _validate_ta_attributes(tree)


# RestrictedPython compiles `x += y` into `_inplacevar_('+=', x, y)`, so the
# sandbox has to supply the operators itself. Dispatch is table-driven but the
# table holds FUNCTIONS, not results: looking an operation up must never
# perform the other eleven. See the note at the `_inplacevar_` binding.
_INPLACE_OPS = {
    "+=": operator.add,
    "-=": operator.sub,
    "*=": operator.mul,
    "/=": operator.truediv,
    "//=": operator.floordiv,
    "%=": operator.mod,
    "**=": operator.pow,
    "&=": operator.and_,
    "|=": operator.or_,
    "^=": operator.xor,
    ">>=": operator.rshift,
    "<<=": operator.lshift,
    "@=": operator.matmul,
}


def _inplace_op(op: str, x: Any, y: Any) -> Any:
    """Apply exactly one augmented-assignment operator."""
    try:
        fn = _INPLACE_OPS[op]
    except KeyError:
        raise TypeError(f"unsupported augmented assignment: {op}") from None
    return fn(x, y)


class _PrintPassthrough:
    """
    RestrictedPython compiles `print(x)` → `_print_()(x)`. The default
    PrintCollector buffers output, but we want stdout to flow through to
    the redirect_stdout buffer wrapping each notebook cell. This shim
    delegates calls back to the real Python print().
    """
    def __init__(self, _ignored: Any = None) -> None:
        pass

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        # The real print() is in builtins_ns and writes to sys.stdout, which
        # the kernel exec wrapper has redirected to a per-cell buffer.
        print(*args, **kwargs)

    def _call_print(self, *args: Any, **kwargs: Any) -> None:
        print(*args, **kwargs)


def _build_sandbox_globals() -> Dict[str, Any]:
    """Construct the exec namespace the user code runs in.

    `__builtins__` must be populated with the safe builtins PLUS our
    guarded `__import__` — Python's import machinery looks up the hook via
    `__builtins__['__import__']`, not via the module globals.
    """
    builtins_ns: Dict[str, Any] = dict(safe_builtins)
    builtins_ns["__import__"] = _guarded_import
    # backtesting.py uses hasattr heavily; users also use min/max/abs.
    # RestrictedPython's safe_builtins already includes these, but some edge
    # cases (enumerate, zip, sum, any, all) may be missing — add them.
    import builtins as _b
    for name in ("min", "max", "abs", "len", "range", "enumerate", "zip",
                 "sum", "any", "all", "round", "sorted", "reversed",
                 "list", "dict", "tuple", "set", "str", "int", "float", "bool",
                 "isinstance", "issubclass", "hasattr",
                 "print", "repr", "type", "callable", "iter", "next"):
        if name not in builtins_ns and hasattr(_b, name):
            builtins_ns[name] = getattr(_b, name)
    # SECURITY: never expose the *real* getattr/setattr/delattr as sandbox
    # builtins. The real getattr lets user code fetch a dunder by runtime string
    # — getattr(o, '__subclasses__') — and walk the type tree to __import__,
    # bypassing BOTH the literal-dunder AST check and the _getattr_ guard. Bind
    # getattr to RestrictedPython's safer_getattr (rejects underscore names) and
    # expose no setattr/delattr. Capability-level guarantee that holds even if an
    # AST gate misses a name. Regression: tests/test_kernel_sandbox.py.
    builtins_ns["getattr"] = _sandbox_getattr
    builtins_ns.pop("setattr", None)
    builtins_ns.pop("delattr", None)

    g: Dict[str, Any] = {
        "__builtins__": builtins_ns,
        "__name__": "user_strategy",
        # RestrictedPython compiles class definitions to look up __metaclass__
        # in the enclosing scope; point it at `type` so user Strategy
        # subclasses get built as normal classes.
        "__metaclass__": type,
        "_getattr_": _sandbox_getattr,
        "_getiter_": iter,
        "_iter_unpack_sequence_": guarded_iter_unpack_sequence,
        # `a, b = pair` (non-loop tuple unpacking) requires this guard.
        "_unpack_sequence_": guarded_unpack_sequence,
        # Notebook cells need print(); strategy classes occasionally do too.
        # See _PrintPassthrough above.
        "_print_": _PrintPassthrough,
        # RestrictedPython renames some operators; provide transparent pass-through.
        "_write_": lambda x: x,
        "_getitem_": lambda obj, key: obj[key],
        # NOTE: this MUST stay a lazy dispatch. It was written as a dict
        # literal indexed by `op`, which evaluates all twelve operations
        # before choosing one — so `acc += 1.5` also ran `x & y` and `x / y`.
        # Every float accumulator (running P&L, ATR, vol, weighted score)
        # therefore died with "unsupported operand type(s) for &: 'float' and
        # 'float'", or "float division by zero" when the right-hand side was 0,
        # naming an operator the user never wrote. Integers with a non-zero RHS
        # happened to survive, which is why it went unnoticed.
        "_inplacevar_": _inplace_op,
        # Pre-import common quant libs so strategies don't need boilerplate.
        "np": np,
        "pd": pd,
        "Strategy": Strategy,
        "crossover": crossover,
    }
    return g


def _extract_strategy_class(ns: Dict[str, Any]) -> type:
    """Find the single user-defined Strategy subclass in the exec'd namespace."""
    candidates = [
        v for k, v in ns.items()
        if isinstance(v, type) and issubclass(v, Strategy) and v is not Strategy
    ]
    if not candidates:
        raise ValueError("no Strategy subclass found in submitted code")
    if len(candidates) > 1:
        raise ValueError(
            f"multiple Strategy subclasses found ({[c.__name__ for c in candidates]}); "
            f"submit exactly one"
        )
    return candidates[0]


# ─── C3: strategy parameter discovery + override ───────────────────────────
def _numeric_literal(node: ast.expr) -> Optional[Union[int, float]]:
    """Return the numeric value of `node` if it's an int/float literal
    (including a negative literal via UnaryOp USub), else None. PRESERVES the
    literal's type: an int default must stay int so overrides can be applied
    with the same type (pandas rolling(window=...) rejects floats). Reused from
    the same AST-walking style as `_ast_safety_check` / `_validate_ta_attributes`."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _numeric_literal(node.operand)
        return -inner if inner is not None else None
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    return None


def _discover_strategy_params(code: str, strategy_cls_name: str) -> Dict[str, Union[int, float]]:
    """Parse `code` and collect class-level assignments in the named Strategy
    subclass whose value is a numeric literal and whose name doesn't start
    with '_'. Returns {name: default_value}.

    Only plain `Assign` nodes are considered (matches how strategy authors
    write `n_lookback = 20`); `AnnAssign` (`n_lookback: int = 20`) is also
    supported since `_ast_safety_check` permits it at module level.
    """
    tree = ast.parse(code)
    params: Dict[str, Union[int, float]] = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != strategy_cls_name:
            continue
        for item in node.body:
            if isinstance(item, ast.Assign):
                value = _numeric_literal(item.value)
                if value is None:
                    continue
                for target in item.targets:
                    if isinstance(target, ast.Name) and not target.id.startswith("_"):
                        params[target.id] = value
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                if item.value is None or item.target.id.startswith("_"):
                    continue
                value = _numeric_literal(item.value)
                if value is not None:
                    params[item.target.id] = value
        break
    return params


def _apply_strategy_params(
    strategy_cls: type,
    discovered: Dict[str, Union[int, float]],
    overrides: Dict[str, float],
) -> None:
    """Override class-level numeric attributes on `strategy_cls` with caller
    values. SECURITY: only names present in `discovered` (i.e. found by
    `_discover_strategy_params` as numeric class-level literals in the
    Strategy subclass) may be set — never an arbitrary attribute name.
    Raises ValueError on an unknown name or a non-finite value."""
    for name, value in overrides.items():
        if name not in discovered:
            raise ValueError(f"Unknown strategy parameter '{name}'")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"Strategy parameter '{name}' must be a finite number")
        # Type-preserving override: an int-typed default (e.g. a lookback used
        # as pandas rolling(window=...)) must stay int — a float there crashes
        # the strategy. Non-integral overrides of int params are rejected
        # loudly instead of silently truncated.
        if isinstance(discovered[name], int):
            if float(value) != int(value):
                raise ValueError(
                    f"Strategy parameter '{name}' expects an integer (got {value})"
                )
            setattr(strategy_cls, name, int(value))
        else:
            setattr(strategy_cls, name, float(value))


def _strategy_params_response(
    discovered: Dict[str, Union[int, float]],
    overrides: Optional[Dict[str, float]],
) -> List[Dict[str, Any]]:
    """Build the `strategyParams` response list: default = discovered literal,
    value = effective value after any override (same as default otherwise)."""
    overrides = overrides or {}
    return [
        {"name": name, "value": overrides.get(name, default), "default": default}
        for name, default in discovered.items()
    ]


# ─── Timeout helper (signal-based, main thread only) ───────────────────────
class _TimeoutError(Exception):
    pass


class _EngineKilledError(Exception):
    """The forked run died without answering — on a 2GB machine, almost always
    the kernel's OOM killer (SIGKILL). Not the strategy's fault, and not a
    timeout: the endpoints answer 503 `{"engineKilled": true}` so the app says
    the engine stopped mid-run instead of blaming (and "repairing") the code."""

    def __init__(self, exitcode: Optional[int]):
        self.exitcode = exitcode
        how = f"was killed (signal {-exitcode})" if isinstance(exitcode, int) and exitcode < 0 else f"exited (code {exitcode}) without a result"
        super().__init__(f"the engine process running this backtest {how}")


class _SeccompFailedError(Exception):
    """Lane P stage 2 (5): a run that must run under the syscall backstop (`requireSeccomp`, sent by the app for every
    run through the agent API) was forked, and its child could not install the filter: the strategy did not run. The
    endpoints answer 503 `{"seccompFailed": true}`; the app refuses the run, typed, and says no result."""


class _EngineOverloadedError(Exception):
    """The run reached the wall-clock backstop with its CPU budget unspent: the
    machine was too loaded to give it the CPU it needed (shared vCPUs throttled
    to their baseline, every slot busy). Not the strategy's fault — it had used
    only part of its CPU budget — and not "nothing ran" either, so the app must
    not queue it again. The endpoints answer 503 `{"engineOverloaded": true}`."""

    def __init__(self, cpu_seconds: float, cpu_limit: int, wall_limit: float):
        self.cpu_seconds = cpu_seconds
        super().__init__(
            f"the engine was too loaded to finish this backtest within {wall_limit:g}s "
            f"(the run had used {cpu_seconds:.1f}s of its {cpu_limit}s CPU budget)"
        )


def _run_with_timeout(fn, seconds: int):
    """
    Run `fn` with a hard wall-clock cap.

    SIGALRM only works on the main thread of the main interpreter — under
    uvicorn/FastAPI the request handler runs in a worker thread, so SIGALRM
    is unusable there. We use a thread-join fallback in that case.

    NB: the thread fallback cannot *kill* CPU-bound Python code. If a
    strategy runs an infinite loop, the daemon thread keeps consuming CPU
    until the container is stopped. In production, rely on the container
    memory/CPU cap + uvicorn worker recycle to clean up. The 60s Docker
    `--stop-timeout` is the ultimate backstop.
    """
    is_main = threading.current_thread() is threading.main_thread()
    if is_main and hasattr(signal, "SIGALRM"):
        def _on_alarm(_signum, _frame):
            raise _TimeoutError(f"backtest exceeded {seconds}s timeout")
        old = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(seconds)
        try:
            return fn()
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    else:
        result: List[Any] = []
        error: List[BaseException] = []
        def _target():
            try:
                result.append(fn())
            except BaseException as e:
                error.append(e)
        t = threading.Thread(target=_target, daemon=True)
        t.start()
        t.join(seconds)
        if t.is_alive():
            raise _TimeoutError(f"backtest exceeded {seconds}s timeout")
        if error:
            raise error[0]
        return result[0] if result else None


# Fork-based process isolation is gated to Linux (prod + CI). Forking after the
# uvicorn threadpool + native BLAS has initialized is unsafe on macOS, so dev
# falls back to the in-process thread timeout.
_CAN_FORK_ISOLATE = hasattr(os, "fork") and sys.platform.startswith("linux")


def _disable_child_network() -> None:
    """Egress kill inside the forked exec child (defense in depth on top of the
    AST I/O-method denylist). Replaces socket constructors with a stub that
    refuses to connect, so even if an allowed module ever grew a network path,
    strategy code cannot reach the network. Runs ONLY in the forked child, so
    the parent process's own networking is untouched. No-op on the non-fork
    thread-timeout fallback (there the denylist is the sole guard — see comment
    at the call site in _run_isolated)."""
    import socket as _socket

    def _blocked(*_a, **_k):
        raise OSError("network access is disabled in the backtest sandbox")

    _socket.socket = _blocked            # type: ignore[assignment]
    _socket.create_connection = _blocked  # type: ignore[assignment]


# ─── Kernel-enforced syscall backstop (seccomp) ────────────────────────────
#
# The Python-level socket monkeypatch above is bypassable (a subprocess reaches
# the network without touching Python's socket module). seccomp closes that at
# the KERNEL: it blocks the syscalls a backtest never uses but a sandbox escape
# needs — network egress (socket/connect) and running a program
# (execve/execveat) + ptrace. Installed in the forked child ONLY, right before
# untrusted code runs, so the parent server is untouched.
#
# Controlled by QW_SECCOMP_ENABLED (default on). It ACTIVATES only if a boot-time
# self-test round-trips (fork → filter → pandas compute → Queue delivery) on THIS
# host — so an environment without libseccomp, or where the filter would break a
# real backtest, auto-disables rather than breaking runs. The AST guards remain
# the primary defense; seccomp is defense-in-depth.
_SECCOMP_ENABLED = os.environ.get("QW_SECCOMP_ENABLED", "1").strip() != "0"
_SECCOMP_BLOCKED_SYSCALLS = ("socket", "connect", "execve", "execveat", "ptrace", "socketcall")


def _install_seccomp() -> None:
    """Load the seccomp filter into the CURRENT process (call only in a child
    that is about to run untrusted code). Raises on any failure so the caller
    can decide; never call in the parent server process."""
    import ctypes
    import ctypes.util

    path = ctypes.util.find_library("seccomp")
    if not path:
        raise RuntimeError("libseccomp not found")
    lib = ctypes.CDLL(path, use_errno=True)
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.restype = ctypes.c_int
    lib.seccomp_load.argtypes = [ctypes.c_void_p]

    SCMP_ACT_ALLOW = 0x7FFF0000
    act_errno_eperm = 0x00050000 | (1 & 0xFFFF)  # SCMP_ACT_ERRNO(EPERM)
    ctx = lib.seccomp_init(SCMP_ACT_ALLOW)
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    for name in _SECCOMP_BLOCKED_SYSCALLS:
        num = lib.seccomp_syscall_resolve_name(name.encode())
        if num < 0:
            continue  # syscall undefined on this arch (e.g. socketcall on arm64)
        if lib.seccomp_rule_add(ctx, act_errno_eperm, num, 0) != 0:
            raise RuntimeError(f"seccomp_rule_add failed for {name}")
    if lib.seccomp_load(ctx) != 0:
        raise RuntimeError("seccomp_load failed")


def _seccomp_selftest() -> bool:
    """Verify — on THIS host, at boot — that the filter installs AND a real
    fork→compute→Queue round-trip still works under it. Returns True only if the
    child computed the expected value and delivered it. Fail-safe: any error /
    timeout / wrong value → False (seccomp stays OFF, backtests run normally)."""
    if not _SECCOMP_ENABLED or not _CAN_FORK_ISOLATE:
        return False
    try:
        ctx = multiprocessing.get_context("fork")
        q: "multiprocessing.Queue" = ctx.Queue()

        def _probe() -> None:
            try:
                _install_seccomp()
                df = pd.DataFrame({"c": np.arange(500, dtype=float)})
                q.put(("ok", float(df["c"].rolling(20).mean().iloc[-1])))
            except BaseException as e:  # noqa: BLE001
                q.put(("err", f"{type(e).__name__}: {e}"))

        p = ctx.Process(target=_probe, daemon=True)
        p.start()
        try:
            kind, payload = q.get(timeout=5)
        except queue.Empty:
            kind, payload = "err", "selftest timeout (result delivery blocked?)"
        finally:
            p.join(2)
            if p.is_alive():
                p.kill()
        ok = kind == "ok" and isinstance(payload, float)
        if ok:
            log.info("seccomp: self-test passed — syscall backstop ARMED for backtests")
        else:
            log.warning("seccomp: self-test failed (%s) — running WITHOUT the backstop", payload)
        return ok
    except Exception as e:  # noqa: BLE001 — never let the self-test crash startup
        log.warning("seccomp: self-test error (%s) — running WITHOUT the backstop", e)
        return False


# Armed once at import (uvicorn --workers 1). False on macOS/CI (no libseccomp)
# and anywhere the round-trip doesn't hold — so this is safe to ship default-on.
_SECCOMP_ACTIVE = _seccomp_selftest()


def _engine_killed_response(e: "_EngineKilledError") -> JSONResponse:
    log.error("engine child died mid-run: %s", e)
    return JSONResponse(status_code=503, content={"ok": False, "engineKilled": True, "error": str(e)})


def _engine_overloaded_response(e: "_EngineOverloadedError") -> JSONResponse:
    # `ok: false` is what keeps the app from reading this 503 as "busy, nothing
    # was run" and sending the run again (lib/pythonBacktester.ts isEngineBusyReply).
    log.error("engine overloaded mid-run: %s", e)
    return JSONResponse(status_code=503, content={"ok": False, "engineOverloaded": True, "error": str(e)})


# The CPU budget of one run on /run, /diagnose and /portfolio (RLIMIT_CPU in the forked child). The app's wait is tied
# to it: lib/pythonBacktester.ts ENGINE_RUN_CPU_SECONDS, held equal by tests/engineTimeoutAlignment.test.ts.
_RUN_CPU_SECONDS = 120

# The wall-clock backstop on a forked run. Below the app's 150 s client budget
# (lib/pythonBacktester.ts DEFAULT_RUN_TIMEOUT_MS) so the engine answers first.
_WALL_BACKSTOP_SECONDS = 140.0

# The memory one forked run may add to what it inherited at fork: RLIMIT_AS in the child is the address space mapped
# at fork plus this. Inherited + budget, not one absolute cap, because the child starts with the parent's whole
# mapping (the request bars already parsed, other runs' data, every server thread's stack and malloc arena), and that
# varies with load. An absolute cap low enough to matter would fail correct runs on a busy machine.
#
# Sized 2026-12-17 (macOS dev, python 3.13 / pandas 2.2.3): the run's own heap, measured with tracemalloc around the function the
# child runs, peaked at 74 MB (two indicators) and 89 MB (twelve indicators) on a 250k-bar /run, the RunRequest
# ceiling, and at 28 MB on a 10-symbol x 20k-bar /portfolio. Address space runs above heap (malloc
# arenas are reserved 64 MB at a time, the answer's feeder thread maps a stack), so 1 GiB leaves several times what a
# real run uses. It also stops a runaway strategy well before the machine (2 GB, fly.toml) runs out while it is the
# heavy run there, which is when the OOM killer used to end it as an engine fault.
_RUN_MEMORY_BUDGET_BYTES = 1024 * 1024 * 1024
_PROC_SELF_STATM = "/proc/self/statm"


def _run_address_space_cap() -> Optional[int]:
    """RLIMIT_AS for a forked run, read in the child: what it has mapped now plus _RUN_MEMORY_BUDGET_BYTES. None where
    the mapping cannot be read (macOS dev: no /proc, and RLIMIT_AS is not enforced there anyway)."""
    try:
        with open(_PROC_SELF_STATM, "rb") as f:
            pages = int(f.read().split()[0])
    except (OSError, IndexError, ValueError):
        return None
    return pages * os.sysconf("SC_PAGE_SIZE") + _RUN_MEMORY_BUDGET_BYTES


def _isolated_verdict(cpu_seconds: float, wall_seconds: float, cpu_limit: float, wall_limit: float) -> str:
    """Where a forked run that has not answered stands against its two budgets.

    'strategy-timeout' — it spent its CPU budget: the strategy's own cost, so the
        endpoints answer today's 504 "backtest exceeded Ns timeout" (and the app
        repairs). Checked first: a run that did spend it is the strategy's even
        if the wall backstop has also passed.
    'overloaded' — the wall backstop passed with CPU to spare: the machine did
        not give the run the CPU it needed. Not the strategy.
    'ok' — inside both: keep waiting.
    """
    if cpu_seconds >= cpu_limit:
        return "strategy-timeout"
    if wall_seconds >= wall_limit:
        return "overloaded"
    return "ok"


def _child_cpu_seconds(pid: int) -> float:
    """utime + stime of a live child, all its threads, from /proc (Linux). 0.0
    where it cannot be read — which can only ever read as "overloaded" at the
    backstop, never blame the strategy without a measurement."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            fields = f.read().rsplit(b")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, IndexError, ValueError):
        return 0.0


def _sandbox_armed() -> bool:
    """Whether a forked run here installs the syscall backstop: seccomp passed its boot self-test and runs fork."""
    return bool(_SECCOMP_ACTIVE and _CAN_FORK_ISOLATE)


def _run_isolated(fn, seconds: int, wall_seconds: Optional[float] = None, require_seccomp: bool = False):
    """
    Run `fn` in a FORKED child we can HARD-KILL (F18). A daemon thread cannot be
    killed, so a CPU-bound runaway strategy would burn the shared vCPU until the
    container stops; a forked child can be terminated.

    The budget is the child's CPU TIME, not wall time. Until 2026-10-15 it was
    `seconds` of wall clock, and the Phase 4 load test showed what that does on
    shared vCPUs: once the burst balance is spent a run gets a fraction of a CPU,
    so a correct strategy needing 30 s of CPU was killed at 120 s of wall and
    answered 504 "backtest exceeded 120s timeout" — the strategy blamed, and the
    app's repair round sent correct code to the model, charged to the trader.
    Now:

      • `seconds` of CPU, enforced by the kernel (RLIMIT_CPU in the child). A
        run that spends it ends on SIGXCPU and is still the 504 strategy timeout
        — that one IS the strategy. SIGXCPU keeps its default action (the
        process ends), so no `except` in strategy code can swallow it.
      • `wall_seconds` (default _WALL_BACKSTOP_SECONDS) of wall clock as a
        BACKSTOP, under the app's client budget. Reaching it with CPU to spare
        (`_isolated_verdict`) is the machine, not the code:
        _EngineOverloadedError, answered 503 `{"engineOverloaded": true}`,
        which the app shows as an engine fault — no repair, no charge, and not
        re-queued as "busy".
      • Memory, capped by the kernel (RLIMIT_AS in the child: what it inherited
        plus _RUN_MEMORY_BUDGET_BYTES, Linux). An allocation past it raises
        MemoryError inside the run, relayed like any exception the strategy
        raised: "Strategy execution failed: MemoryError: …", the strategy's own
        failure, as a spent CPU budget is.
      • A child that dies any other way without answering is _EngineKilledError
        (almost always the OOM killer).

    `fn` MUST return a PICKLABLE value (the adapted result dict): backtesting.py
    `stats` hold the exec-defined Strategy class and are NOT picklable, so the
    child runs the FULL run+adapt and returns only primitives. Fork inherits the
    parent memory, so the closure + its captured DataFrame/Strategy need no
    pickling — only the result/error string crosses the pipe.

    Where fork isn't available/safe (macOS dev) this falls back to the in-process
    thread timeout, which stays WALL-CLOCK `seconds`: a thread can be neither
    CPU-limited on its own nor killed.

    `require_seccomp` (Lane P stage 2 (5)): the run must run under the syscall backstop, or not at all — no thread
    fallback, and a child that cannot install the filter runs nothing (_SeccompFailedError). Without it, the backstop is
    best-effort, as before.
    """
    if require_seccomp and not _sandbox_armed():
        raise _SeccompFailedError("the syscall backstop is not armed on this engine")
    if not _CAN_FORK_ISOLATE:
        return _run_with_timeout(fn, seconds)
    if wall_seconds is None:
        wall_seconds = _WALL_BACKSTOP_SECONDS

    ctx = multiprocessing.get_context("fork")
    q: "multiprocessing.Queue" = ctx.Queue()

    def _worker() -> None:
        import gc
        import resource

        # The CPU budget (see above). The kernel sends SIGKILL at the hard limit
        # if SIGXCPU were ever ignored; no core file for either exit.
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds + 5))
        signal.signal(signal.SIGXCPU, signal.SIG_DFL)
        # The memory cap (see _RUN_MEMORY_BUDGET_BYTES): an allocation past it fails inside the strategy as a
        # MemoryError instead of the machine running out and the OOM killer ending the run as an engine fault.
        cap = _run_address_space_cap()
        if cap is not None:
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
        _disable_child_network()
        if _SECCOMP_ACTIVE:
            # Kernel backstop: verified at boot to not break a real backtest.
            # Best-effort — the AST guards + monkeypatch remain even if this
            # one child somehow fails to install it — unless the run requires it
            # (Lane P stage 2 (5)): then the child runs nothing.
            try:
                _install_seccomp()
            except Exception as e:  # noqa: BLE001
                if require_seccomp:
                    q.put(("seccomp", f"{type(e).__name__}: {e}"))
                    return
        try:
            q.put(("ok", fn()))
        except BaseException as e:  # noqa: BLE001 — relayed to the parent
            # Free what the run held first: a run stopped by the memory cap has none left, and building and sending
            # the answer needs some. The frames' locals go; the file and line _strategy_line reads stay.
            traceback.clear_frames(e.__traceback__)
            gc.collect()
            # The traceback does not cross the pipe, so the strategy line goes with the text.
            q.put(("err", (f"{type(e).__name__}: {e}", _strategy_line(e))))

    p = ctx.Process(target=_worker, daemon=True)
    p.start()
    started = time.monotonic()
    try:
        # Polled, not one blocking get: a child the kernel OOM-killed never
        # answers, and a single get(timeout=seconds) sat out the whole 120s and
        # then reported "backtest exceeded 120s timeout" — the STRATEGY blamed,
        # and the app's repair round sent correct code to the model for it.
        while True:
            try:
                kind, payload = q.get(timeout=min(0.5, max(0.01, started + wall_seconds - time.monotonic())))
                break
            except queue.Empty:
                if not p.is_alive():
                    if p.exitcode == -signal.SIGXCPU:
                        # The kernel ended it at RLIMIT_CPU: it spent its CPU budget.
                        raise _TimeoutError(f"backtest exceeded {seconds}s timeout")
                    # Gone without answering. An answer queued just before it
                    # exited is still in the pipe: read once more before saying so.
                    try:
                        kind, payload = q.get(timeout=1)
                        break
                    except queue.Empty:
                        raise _EngineKilledError(p.exitcode)
                cpu = _child_cpu_seconds(p.pid)
                verdict = _isolated_verdict(cpu, time.monotonic() - started, seconds, wall_seconds)
                if verdict != "ok":
                    p.terminate()
                    p.join(1)
                    if p.is_alive():
                        p.kill()
                    if verdict == "strategy-timeout":
                        raise _TimeoutError(f"backtest exceeded {seconds}s timeout")
                    raise _EngineOverloadedError(cpu, seconds, wall_seconds)
    finally:
        p.join(2)
        if p.is_alive():
            p.kill()
    if kind == "seccomp":
        raise _SeccompFailedError(f"the syscall backstop could not be installed for this run ({payload})")
    if kind == "err":
        message, line = payload
        err = RuntimeError(message)
        err.strategy_line = line  # type: ignore[attr-defined]
        raise err
    return payload


# ─── Request / response schema ─────────────────────────────────────────────
class OhlcvBar(BaseModel):
    # extra='allow' lets the client attach SECONDARY-SYMBOL columns (e.g.
    # `SPY_Close`, `SPY_High`) alongside the 6 core fields. Pydantic v2 drops
    # unknown keys by default; with extra='allow' they survive on the model and
    # are merged into the DataFrame by `_ohlcv_to_dataframe`. backtesting.py
    # 0.3.3 then exposes any extra df column as `self.data.<ColumnName>` with no
    # further config — that's the whole secondary-as-signal integration path.
    model_config = ConfigDict(extra="allow")

    date: Optional[str] = None
    open: float
    high: float
    low: float
    close: float
    volume: Optional[float] = None

    @model_validator(mode="after")
    def _validate_ohlc(self) -> "OhlcvBar":
        # Reject garbage bars at the door. Without this, a corrupted feed (or a
        # buggy/malicious caller) yields a confidently-SUCCESSFUL backtest with a
        # fabricated win rate / Sharpe instead of an error — the opposite of the
        # product's honesty mandate. A raised ValueError surfaces as a 422.
        for name, v in (("open", self.open), ("high", self.high), ("low", self.low), ("close", self.close)):
            if not math.isfinite(v):
                raise ValueError(f"OHLCV bar {name} must be finite (got {v!r})")
        if self.volume is not None and not math.isfinite(self.volume):
            raise ValueError(f"OHLCV bar volume must be finite (got {self.volume!r})")
        if self.high < self.low:
            raise ValueError(f"OHLCV bar has high ({self.high}) < low ({self.low})")
        if self.high < max(self.open, self.close) or self.low > min(self.open, self.close):
            raise ValueError(
                "OHLCV bar high/low do not bracket open/close "
                f"(o={self.open}, h={self.high}, l={self.low}, c={self.close})"
            )
        return self


class RunRequest(BaseModel):
    code: str = Field(..., max_length=50_000)
    # MEMORY CEILING, not a taste limit. Measured on this machine 2026-08-07
    # (python 3.12.13 / pandas 2.2.3 / backtesting 0.3.3), peak RSS across the
    # real json → pydantic → DataFrame ingest path:
    #     100k bars → 300 MB    200k → 494 MB    300k → 701 MB
    #     ⇒ peak_MB ≈ 105 + 0.002 × bars
    # Validating `List[OhlcvBar]` with extra='allow' is the dominant term (one
    # model + one extras dict per bar: +189MB at 300k).
    #
    # The old limit was 500_000 — ≈1.1GB of peak RSS, on a 512MB VM. Nothing
    # rejected it, so the box was simply OOM-killed mid-run and the caller saw a
    # dropped connection ("strategy engine is temporarily unavailable"). The VM
    # is now 2048MB and the app-side budget is 200k (FUTURES_STORE_BUDGET in
    # lib/chatOrchestrator.ts); this sits just above that so a legitimate run
    # passes while anything that would threaten the box is REFUSED with a clear
    # 422 naming the limit. Raising it means re-running that measurement.
    ohlcv: List[OhlcvBar] = Field(..., min_length=50, max_length=250_000)
    cash: float = 100_000.0
    commission: float = 0.001
    # Per-trade slippage as a fraction of price (e.g. 0.0005 = 5 bps). The chat
    # flow passes a small default on intraday timeframes so fills are honest.
    # Clamped to [0, 0.005] in _do_run (mirrors the commission clamp).
    slippage: float = 0.0
    # C3: optional overrides for the strategy's class-level numeric params
    # (discovered via `_discover_strategy_params`). Only names that discovery
    # returns may be overridden — see `_apply_strategy_params`.
    params: Optional[Dict[str, float]] = None
    # Futures contract multiplier (ES 50, NQ 20, MES 5, ...). 1.0 = cash
    # instrument. See _ContractSizing for why this is needed and what it does.
    multiplier: float = 1.0
    # The instrument trades in fractions of a unit (crypto spot). Sizes stay in
    # COINS; the engine counts them in units of 1/COIN_UNITS of a coin. See
    # `_unit_scales`.
    fractionalUnits: bool = False
    # A cost in PRICE, charged per unit on every fill: a stated FX spread in
    # pips (round 81, P2). The lib sends half a round-trip spread, or the whole
    # figure when the trader said per side. See `_cost_charged_strategy`.
    spreadPerFill: float = 0.0
    # A flat fee in US DOLLARS charged on every fill, whatever its size: "$1 per order" (round 98, P1). No fraction of
    # notional and no price per unit is a flat figure, so it is its own field: each fill debits it, times the run's cash
    # scale, from cash. 0 — the default, and every request that does not send it — charges nothing and the response says
    # nothing new; above $500 a fill is a typing slip, refused. Acknowledged in `costModel.perFillUsd`.
    # See `_cost_charged_strategy`.
    perFillUsd: float = Field(0.0, ge=0.0, le=500.0)
    # D181 P11 (beta.shorting): the stock-borrow fee a SHORT pays, as a fraction of notional a year (0.01 = 1% a year).
    # Charged in cash as each short closes, at the kit's formula: entry notional x rate x calendar days held / 365. Longs
    # pay nothing. 0, the default, and every request that does not send it, charges nothing and the response says nothing
    # new. Needs dated bars (days held). Acknowledged in `costModel.borrow`. See `_borrow_charged_strategy`.
    borrowRatePerYear: float = Field(0.0, ge=0.0, le=5.0)
    # Leverage the trader STATED, already capped by the app for the asset class
    # (lib/leverageCaps.ts). Applied to a cash instrument (multiplier exactly
    # 1) through backtesting.py's own margin, `margin = 1 / leverage`; 1.0 —
    # the default, and everything the trader did not state — is the cash model
    # byte for byte. Futures keep DEFAULT_FUTURES_MARGIN and ignore it.
    leverage: float = Field(1.0, ge=1.0, le=50.0)
    # A pasted Pine script's `pyramiding=` (2026-09-30, T1): up to this many
    # entries may be open in one direction, as TradingView holds them. 1 — the
    # default — is exclusive orders, byte for byte as before. See
    # `_contract_sized_strategy`.
    pyramiding: int = Field(1, ge=1, le=100)
    # A pasted Pine script's sizes (2026-09-30, M1): a fraction of equity is of
    # EQUITY, as TradingView's percent_of_equity is, not of the margin available
    # times the leverage, as backtesting.py reads it. Without it a script at
    # margin_long=25 sizing 100% of equity would hold 4x its equity.
    fractionsOfEquity: bool = False
    # The first `tradeFromIndex` bars are indicator WARM-UP, sent from before
    # the tested window (round 83, P8). The strategy runs over them but places
    # no order there, and every figure returned covers the window only. See
    # `_trade_from_strategy` and `_window_stats`.
    tradeFromIndex: int = Field(0, ge=0)
    # Owner decision 2026-10-29 ("Track from today", lib/tracking/run.ts): a forward-tracking run tests only the bars
    # that came after a strategy was saved, from its first day on, so its window may be as short as ONE bar after the
    # warm-up. Every other run keeps the 50-bar floor exactly. Refused without warm-up bars (`tradeFromIndex` > 0): a
    # tracker's window always follows the history its indicators warmed up on.
    forwardTrack: bool = False
    # New York dates of scheduled early closes in the data, sent only when the
    # trader's recorded rule is to be flat by a time or the session's end: the
    # engine holds that rule on them. See `_early_close_flat_strategy`.
    flatOnEarlyClose: List[str] = Field(default_factory=list, max_length=1000)
    # Sent under the same recorded rule on intraday US stock and ETF bars: the
    # engine holds it at the end of EVERY session in the data, early closes
    # included. See `_session_end_flat_bars`.
    flatAtSessionEnd: bool = False
    # Cash dividends on stock and ETF bars (C5, 2026-10-12), each on the first
    # bar of its ex-date session. Sent, possibly empty, only when every bar
    # carries the data vendor's dividend record; absent, the run is a price
    # return, byte for byte as before. See `_dividend_credited_strategy`.
    dividends: Optional[List["DividendOnBar"]] = Field(None, max_length=5000)
    # Release dates from official records (FOMC, CPI, NFP, a company's SEC
    # 8-K Item 2.02 filings), sent by the app when the code imports
    # `qw_features.events` (lib/events/runEvents.ts). Dates and times only.
    events: Optional[Dict[str, Any]] = None
    # 2026-10-12: when the run takes no trade and asked for no order, run the
    # code once more with its `if` tests counted (entry_chain.py) and return
    # what stopped the entry as `result.entryChain`. Absent: nothing changes.
    diagnoseZeroEntries: bool = False
    # Round r103 (P5): the window's own bar indices (a trade's `entryIndex` scale) whose entry conditions the answer should
    # say: for each, which condition of the code's entry held and which did not, proved against this run
    # (entry_chain.py `trace_gates`) and returned as `result.gateTrace`. At most 200. Absent or empty: nothing is traced
    # and the run is byte for byte as before; an engine that predates it ignores the field.
    traceBars: List[int] = Field(default_factory=list, max_length=200)
    # Lane P stage 2 (5): run under the syscall backstop or not at all (the app sends it for every run through the
    # agent API). Refused up front when it is not armed here; a child that cannot install it runs nothing. Every /run
    # answer after the run started says whether it was armed (`seccompActive`). Absent: best-effort, as before.
    requireSeccomp: bool = False


class DividendOnBar(BaseModel):
    # `bar` indexes `ohlcv` (warm-up bars included). `amount` is per unit held,
    # in the bars' own price units: the lib scales the vendor's per-share
    # figure by the same split factor as that session's prices.
    bar: int = Field(..., ge=0)
    amount: float = Field(..., gt=0)

    @model_validator(mode="after")
    def _finite(self) -> "DividendOnBar":
        if not math.isfinite(self.amount):
            raise ValueError("a dividend amount must be finite")
        return self


RunRequest.model_rebuild()


def _numeric_stack_self_check() -> Optional[str]:
    """Prove pandas' rolling kernel actually works, at a size real runs reach.

    2026-07-27: the local venv ran Python 3.14, for which pandas 2.2.3 ships no
    wheel, so its `aggregations` extension had been built against a mismatched
    ABI. The result was silent and total: `Series.rolling(w).mean()` returned
    ALL NaN for any array of 32,768 (2**15) elements or more, while returning
    correct values below that. Nothing raised.

    Every indicator built on rolling — SMA, Bollinger, rolling std, most RSI
    implementations — therefore became all-NaN on any series past ~32k bars,
    so strategies took zero trades and the product reported "0 trades ... the
    strategy never entered". That is a true statement about a false cause, and
    it is indistinguishable from a strategy with no signal.

    Production (python:3.12-slim, same pinned versions) is unaffected, and the
    identical pins on 3.13 are correct at 200,000 elements — this is purely an
    interpreter/wheel mismatch. But a numeric stack that fails silently must
    never be trusted to fail loudly on its own.
    """
    n = 40_000  # comfortably past the 2**15 boundary where the break appeared
    probe = pd.Series(np.linspace(100.0, 200.0, n))
    rolled = probe.rolling(10).mean()
    nan_count = int(rolled.isna().sum())
    if nan_count != 9:
        return (
            f"pandas rolling is broken in this environment: a {n}-element "
            f"rolling(10).mean() produced {nan_count} NaNs (expected 9). "
            f"python={sys.version.split()[0]} pandas={pd.__version__} "
            f"numpy={np.__version__}. Indicators would silently evaluate to NaN "
            f"and every strategy would report zero trades. Rebuild the "
            f"environment on a Python version with official wheels for these pins."
        )
    expected = float(np.convolve(probe.to_numpy(), np.ones(10) / 10, mode="valid")[0])
    got = float(rolled.iloc[9])
    if not math.isfinite(got) or abs(got - expected) > 1e-6:
        return (
            f"pandas rolling returned {got!r} where {expected!r} is correct. "
            f"python={sys.version.split()[0]} pandas={pd.__version__} numpy={np.__version__}."
        )
    return None


NUMERIC_STACK_ERROR = _numeric_stack_self_check()
if NUMERIC_STACK_ERROR:
    logging.getLogger(__name__).error("NUMERIC STACK BROKEN: %s", NUMERIC_STACK_ERROR)


class BarOrderError(ValueError):
    """The bars are not in strictly increasing time order (a repeated or
    out-of-order timestamp). Carries the message the caller is shown."""


def _bar_order_refusal(e: "BarOrderError") -> JSONResponse:
    # Pydantic's own 422 shape, with `loc` stopping at ["body","ohlcv"] and a
    # `type`, the way `too_long` does, so the app can name it (describeBadBarRejection).
    return JSONResponse(
        status_code=422,
        content={"detail": [{"loc": ["body", "ohlcv"], "type": "bars_not_increasing", "msg": str(e)}]},
    )


def _ohlcv_to_dataframe(rows: List[OhlcvBar]) -> pd.DataFrame:
    # `utc=True` makes the index contract UNAMBIGUOUS: always tz-aware UTC when
    # the bars carry dates. Without it the tz-awareness depended on how the
    # incoming strings happened to be formatted, so generated strategies could
    # not know whether to localize or convert — and wrote defensive branches
    # like `idx.tz_localize('UTC') if idx.tz is None else idx.tz_convert(...)`
    # that produced a NY-localized index and then compared it against naive
    # Timestamps. Measured on production 2026-08-28: a session-based NQ request
    # failed twice on exactly that, once as a KeyError and once as
    # "Invalid comparison between dtype=datetime64[ns, America/New_York] and
    # Timestamp". It also normalizes mixed offsets, which pandas 2.x otherwise
    # refuses to parse into a single DatetimeIndex.
    idx = (
        pd.to_datetime([r.date for r in rows], utc=True)
        if rows and rows[0].date
        else pd.RangeIndex(len(rows))
    )
    # A repeated or out-of-order timestamp is refused, never quietly kept: a copy
    # of a bar is a real extra bar to the engine (trade indices shift, indicators
    # see the price twice). No silent dedupe here; the app drops exact repeats
    # before the call, so what reaches this point is a feed or upload problem.
    if isinstance(idx, pd.DatetimeIndex) and len(idx) > 1:
        bad = np.flatnonzero(~(idx[1:] > idx[:-1]) & ~(pd.isna(idx[1:]) | pd.isna(idx[:-1])))
        if bad.size:
            i = int(bad[0]) + 1
            kind = "repeats the time of" if idx[i] == idx[i - 1] else "is earlier than"
            raise BarOrderError(
                f"Bars must be in strictly increasing time order. Bar {i} ({rows[i].date}) {kind} "
                f"bar {i - 1} ({rows[i - 1].date}). Remove the repeated or out-of-order rows and send the history again."
            )
    df = pd.DataFrame({
        "Open":   [r.open   for r in rows],
        "High":   [r.high   for r in rows],
        "Low":    [r.low    for r in rows],
        "Close":  [r.close  for r in rows],
        "Volume": [r.volume if r.volume is not None else 0.0 for r in rows],
    }, index=idx)

    # SECONDARY-SYMBOL passthrough: any extra fields the client attached beyond
    # the 6 core OHLCV keys (e.g. `SPY_Close`) become DataFrame columns so the
    # strategy can read them as `self.data.<ColumnName>`. We take the extra-key
    # set from the FIRST row (the client sends a consistent shape) and only
    # attach a column when EVERY row carries a non-None value for it — a
    # half-populated column would silently break alignment, so we drop it.
    coverage_notes: List[str] = []
    if rows:
        # The key set is the UNION across rows, not the first row's.
        #
        # The old code read `rows[0].model_extra` and noted "the client sends a
        # consistent shape". It does not: `mergeSecondarySymbolData` OMITS the
        # key entirely on a bar the secondary has no data for, and a secondary
        # whose history starts later than the primary's therefore has no extra
        # keys at all on row 0. Measured 2026-08-30 on the corpus's ES/NQ case:
        # ES 5m began 07-08 17:40Z and NQ 5m began 07-09 15:40Z, so 252 of
        # 10,000 rows carried nothing, `extra_keys` came back empty, and NOT ONE
        # secondary column was attached. `self.data.NQ_Low` was None and the
        # strategy died inside numpy with "attempt to get argmax of an empty
        # sequence" — no mention of the feed that was missing.
        extra_keys: List[str] = []
        seen = set()
        for r in rows:
            for k in (r.model_extra or {}):
                if k not in seen:
                    seen.add(k)
                    extra_keys.append(k)
        for col in extra_keys:
            values = [getattr(r, col, None) for r in rows]
            missing = sum(1 for v in values if v is None)
            if missing == 0:
                df[col] = values
            else:
                # Partial coverage is attached as NaN rather than dropped. The
                # old rule dropped it "because a half-populated column would
                # silently break alignment" — but dropping it silently breaks
                # the STRATEGY, which then references a column that is not
                # there. NaN keeps the alignment exact, is what pandas and
                # numpy already mean by "no value here", and is what the
                # generated code guards for: every SMT strategy in the corpus
                # tests `np.isfinite(...)` before comparing.
                df[col] = [float("nan") if v is None else v for v in values]
                coverage_notes.append(
                    f"{col} covers {len(values) - missing} of {len(values)} bars"
                )
    # Carried on the frame rather than in module state: the run happens in a
    # forked child, so a global would never make it back.
    df.attrs["columnCoverage"] = coverage_notes
    return df


# ─── BacktestResult adapter ────────────────────────────────────────────────
def _safe_float(x: Any) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _win_rate_pf_expectancy(returns: List[float]) -> Dict[str, Optional[float]]:
    """winRate / profitFactor / expectancy off a per-trade returns array — the
    same definitions used for the headline `metrics` block, so a caller can
    recompute them over a substituted returns array (e.g. the intrabar-
    ambiguity optimistic bound) and stay internally consistent with the
    conservative (recorded) numbers."""
    count = len(returns)
    wins = [r for r in returns if r > 0]
    losses = [r for r in returns if r < 0]
    win_rate = (len(wins) / count) if count else 0.0
    profit_factor = (sum(wins) / abs(sum(losses))) if losses else (None if not wins else None)
    if profit_factor is None and wins:
        profit_factor = float("inf")
    if profit_factor is not None and not math.isfinite(profit_factor):
        profit_factor = None
    expectancy = float(np.mean(returns)) if returns else 0.0
    return {"winRate": win_rate, "profitFactor": profit_factor, "expectancy": expectancy}


# Cap for per-bar response curves. At the 500k-bar request limit, emitting
# equity + drawdown + dates per bar is ~1.5M items (~30-50MB JSON) and can OOM
# the 512MB worker. Downsample to this many points (B2).
MAX_CURVE_POINTS = 5000

# F28 (parity with lib/indicators.ts:1078): cap the trades/year extrapolation so a
# tiny sample span (e.g. a 7-day intraday backtest) can't blow up the annualized
# Sharpe (which scales by √tradesPerYear). 2520 ≈ 10 trades/trading day.
MAX_TRADES_PER_YEAR = 2520.0


def _bar_span_years(df: pd.DataFrame) -> Optional[float]:
    """Wall-clock years covered by the bar index, or None when unknowable."""
    if len(df) <= 1:
        return None
    try:
        span = (
            pd.to_datetime(df.index[-1]) - pd.to_datetime(df.index[0])
        ).total_seconds() / (365.25 * 86400)
    except Exception:
        return None
    return span if span > 0 else None


def _estimate_trades_per_year(df: pd.DataFrame, count: int) -> float:
    """Trades/year from the bar time span (capped at MAX_TRADES_PER_YEAR).
    Falls back to 252 when the span is unknown.

    NB: this uses the BAR span (idle time counts). lib/indicators.ts spans the
    trades themselves because it only receives a trade list — so the two can
    differ for a strategy that sits out part of the window. Both are honest
    about what they measure; only the sidecar's number reaches a VerdictCard."""
    if count <= 0:
        return 252.0
    span_years = _bar_span_years(df)
    if span_years is None:
        return 252.0
    # No floor at 1/yr (round 87, P20): sqrt(rate) is the exact annualisation
    # for any positive rate, so flooring a 0.665-trade-a-year strategy at 1
    # inflated its Sharpe by 1/sqrt(0.665) = 22% (0.60 -> 0.74), and the more
    # sparse the strategy the larger the inflation. Only the ceiling stays: it
    # stops a short intraday window extrapolating to an absurd rate (F28).
    return min(MAX_TRADES_PER_YEAR, count / span_years)



# Realistic futures initial margin as a fraction of notional. CME ES/NQ have
# sat near 5% of notional; the exact number only gates whether an order is
# affordable, never the P&L, which is computed from the true dollar move.
DEFAULT_FUTURES_MARGIN = 0.05

# The smallest account a run starts with; lib/accountSize.ts MIN_STARTING_CASH mirrors it. ROUND 96 (B2,
# chat_mvb9xcuu_875ed933ab): it was $1,000 from the sidecar's first commit, with no recorded reason, and "i got like 500
# quid" was refused. Every reported figure is a ratio of the account and an order it cannot fund in whole units is
# counted and said (`orderFills`, `leverage.subUnitRequests`); the floor only keeps a run off a zero or negative account.
MIN_ENGINE_CASH = 100.0


def _cash_scale_for(multiplier: float) -> int:
    """Integer K such that `contracts x multiplier x K` is never below 1 unit.

    backtesting.py reads a size in (0, 1) as a fraction of equity, so a sub-1
    multiplier would turn "one contract" into "10% of the account". Scaling
    cash by the same K cancels from every reported percentage.
    """
    if not math.isfinite(multiplier) or multiplier <= 0 or multiplier >= 1:
        return 1
    return int(math.ceil(1.0 / multiplier))


# Engine units per coin when an instrument trades in fractions (crypto spot):
# one unit is 0.00000001 of a coin, a satoshi on BTC.
COIN_UNITS = 100_000_000


def _unit_scales(multiplier: float, fractional: bool = False) -> Tuple[float, float]:
    """(units per contract or coin, cash scale) for one run.

    backtesting.py fills whole units only: `int(equity x fraction // price)`,
    and an absolute size must be a whole number. On a $100,000 account BTC
    above $100,000 therefore could not be bought at all, and at $80,000 a
    0.9999 fraction bought ONE coin — round 81 (P3): 172 of the first 175
    orders asked for less than a coin, and the same code with fractional coins
    takes 262 trades, not 153.

    The futures fix already answers this shape (`_cash_scale_for`): scale the
    ORDER SIZE and the CASH by one factor, which cancels from every reported
    percentage and leaves prices untouched. A fractional instrument uses
    COIN_UNITS for both: a fraction of equity becomes floor(equity x COIN_UNITS
    x fraction / price) units — a fractional coin amount, to 1e-8 — and an
    absolute size is that many coins. Stocks and ETFs are not fractional: they
    stay whole shares.
    """
    if fractional:
        return float(COIN_UNITS), float(COIN_UNITS)
    if not math.isfinite(multiplier) or multiplier <= 0:
        return 1.0, 1.0
    k = float(_cash_scale_for(multiplier))
    return multiplier * k, k


def _unit_count(x: float) -> Union[int, float]:
    """A position size as published: whole for shares and contracts, fractional for coins."""
    r = round(float(x))
    return int(r) if abs(float(x) - r) <= 1e-6 * max(1.0, abs(r)) else float(x)


class _ContractPosition:
    """Proxy over backtesting.py's Position: size in CONTRACTS, P&L in dollars.

    Engine units are `contracts x multiplier x K` and engine dollars carry the
    cash scale K, so the two need different divisors. Dividing `.size` by the
    multiplier alone reported 10 contracts for a 1-contract MBT position, and
    `.pl` came back 10x the real dollars. Everything else (`.pl_pct`,
    `.is_long`, `.is_short`, `.close()`, truthiness) is scale-free and forwards
    untouched.
    """

    __slots__ = ("_p", "_unit_scale", "_cash_scale")

    def __init__(self, position: Any, unit_scale: float, cash_scale: float) -> None:
        self._p = position
        self._unit_scale = unit_scale or 1.0
        self._cash_scale = cash_scale or 1.0

    @property
    def size(self) -> float:
        raw = getattr(self._p, "size", 0)
        return raw / self._unit_scale if self._unit_scale else raw

    @property
    def pl(self) -> float:
        raw = getattr(self._p, "pl", 0.0)
        return raw / self._cash_scale if self._cash_scale else raw

    def __getattr__(self, name: str) -> Any:
        return getattr(self._p, name)

    def __bool__(self) -> bool:
        return bool(self._p)

    def __repr__(self) -> str:
        return f"<Position size={self.size:g} contracts pl={self.pl:.2f}>"

def _oco_entry_strategy(strategy_cls: Any) -> Any:
    """Two-sided pending entries under single-position rules (round 88, P3).

    The engine runs with backtesting.py's `exclusive_orders` whenever a
    strategy holds one position at a time: every new order cancels every
    pending entry and closes the open position, so the LATEST signal wins.
    That rule is right for a market order and for a limit re-placed each bar,
    and it silently broke the most common breakout there is: a buy-stop above
    the range and a sell-stop below it, placed on one bar. The sell cancelled
    the buy as it was placed, so the strategy could only ever go short — round
    88's London breakout took 134 of 134 trades short (v1) and 800 of 800 (v2),
    while its own rebuild found the upside broke first on 101 of 204 days.

    The rule now, for an entry that waits for a price (a stop or a limit):
      - an opposite-side waiting entry placed on the SAME bar is kept beside it
        — the two are one-cancels-other; any other waiting entry is replaced as
        before, so a limit re-placed every bar still keeps only the newest;
      - when one side fills, its sibling is cancelled, so one position is held;
      - when the bar opened through one side's level, that side came first and
        fills first; when both levels were reached inside one bar and neither
        at the open, the bar cannot show which came first — the side the code
        placed first fills, and the bar is counted (`ocoBothReached`).
    A market order, and everything about open positions, is unchanged.
    Counted for `orderFills`: pairs placed, siblings cancelled on a fill, and
    fills whose order the bar could not show. Installed beneath every other
    broker hook, so its own hooks run outermost.
    """

    def _reached(o: Any, high: float, low: float) -> bool:
        """The library's own strict trigger test for a waiting entry on this bar."""
        if o.stop:
            return high > o.stop if o.is_long else low < o.stop
        if o.limit:
            return low < o.limit if o.is_long else high > o.limit
        return True

    def _opens_through(o: Any, bar_open: float) -> bool:
        if o.stop:
            return bar_open >= o.stop if o.is_long else bar_open <= o.stop
        if o.limit:
            return bar_open <= o.limit if o.is_long else bar_open >= o.limit
        return False

    class _OcoEntries(strategy_cls):  # type: ignore[valid-type, misc]
        def init(self):
            broker = self._broker
            # The cancelled siblings themselves, not their ids: a freed order's
            # id can be reused by a later order (CI-DIVERGENCE b1).
            self._qw_oco_cancelled: list = []
            self._qw_oco_pairs = 0
            self._qw_oco_both_reached = 0
            data = broker._data

            orig_new = broker.new_order

            def _new(size, limit=None, stop=None, sl=None, tp=None, *, trade=None):
                if trade is not None:
                    return orig_new(size, limit, stop, sl, tp, trade=trade)
                bar = len(data)
                long_ = float(size) > 0
                keep = [
                    o for o in broker.orders
                    if (limit or stop) and not o.parent_trade and (o.limit or o.stop) and o.is_long != long_
                    and getattr(o, "_qw_bar", None) == bar
                ]
                # Every other waiting entry is cancelled here, not by the
                # library: its loop removes from the list it iterates, so with
                # two entries waiting it skips the second.
                for o in list(broker.orders):
                    if not o.parent_trade and o not in keep:
                        o.cancel()
                for o in keep:
                    broker.orders.remove(o)
                order = None
                try:
                    order = orig_new(size, limit, stop, sl, tp, trade=trade)
                finally:
                    # Back in the queue ahead of the new order, in the code's order.
                    at = broker.orders.index(order) if order is not None and order in broker.orders else len(broker.orders)
                    broker.orders[at:at] = keep
                if order is not None:
                    order._qw_bar = bar
                    if keep:
                        self._qw_oco_pairs += 1
                        for o in keep + [order]:
                            o._qw_oco = True
                return order

            broker.new_order = _new

            orig_process = broker._process_orders

            def _process():
                # A side the bar opened through came first: it is processed first.
                try:
                    paired = [o for o in broker.orders if getattr(o, "_qw_oco", False) and not o.parent_trade]
                    first = next((o for o in paired if _opens_through(o, float(data.Open[-1]))), None)
                    if first is not None and paired[0] is not first:
                        broker.orders.remove(first)
                        broker.orders.insert(broker.orders.index(paired[0]), first)
                except Exception:
                    pass
                return orig_process()

            broker._process_orders = _process

            orig_open = broker._open_trade

            def _open(price, size, sl, tp, time_index):
                orig_open(price, size, sl, tp, time_index)
                long_ = float(size) > 0
                high, low, bar_open = float(data.High[-1]), float(data.Low[-1]), float(data.Open[-1])
                for o in list(broker.orders):
                    if o.parent_trade or o.is_long == long_ or not getattr(o, "_qw_oco", False):
                        continue
                    if _reached(o, high, low) and float(price) != bar_open:
                        self._qw_oco_both_reached += 1
                    o.cancel()
                    o._qw_oco_cancelled = True
                    self._qw_oco_cancelled.append(o)

            broker._open_trade = _open
            super().init()

    return _OcoEntries


def _fill_anchored_strategy(strategy_cls: Any) -> Any:
    """A stop or target written `from_fill(f)` is set from the actual fill (engine v10).

    Rounds 87-88 (r88 P1, chat_mupue31e_91b733015b): "a 2% stop" was written
    `self.buy(sl=self.data.Close[-1] * 0.98)`, because backtesting.py needs an
    absolute level when the order is placed — so on the entry bar the stop sat
    2% below the SIGNAL close. An NVDA entry that opened 2.64% above it was
    stopped 4.56% below its fill and recorded as -1R; one that opened 6.1% below
    had its stop above the fill and was stopped at the open. r88 P2 found 16 of
    69 fixed-distance targets that did not pay 2R.

    `qw_features.orders.from_fill(f)` names the distance instead of a level.
    The order is placed with a provisional level `f` from its own reference
    price (the limit or stop, or the signal close), which keeps the library's
    order checks; then, in the broker pass before the library's own, an order
    that will fill on this bar has its levels set `f` from the price it fills
    at — the library's own fill price, computed the library's way — so the
    bracket the trade opens with, and the one the fill bar is checked against,
    is exact. A level passed as a number is untouched: a stop at a range low or
    an ATR distance from the signal bar is anchored where the strategy put it.
    Outermost, so no other wrapper ever sees the marker.
    """
    from qw_features.orders import FromFill

    def _levels(long_: bool, ref: float, sl: Any, tp: Any) -> Tuple[Any, Any]:
        """Each FromFill as a level from `ref` on its side of the order; numbers unchanged."""
        if isinstance(sl, FromFill):
            sl = ref * (1 - sl.frac) if long_ else ref * (1 + sl.frac)
        if isinstance(tp, FromFill):
            tp = ref * (1 + tp.frac) if long_ else ref * (1 - tp.frac)
        return sl, tp

    def _fill_price(o: Any, bar_open: float, high: float, low: float) -> Optional[float]:
        """The price `_Broker._process_orders` would fill this entry at on this bar, or None."""
        long_ = o.is_long
        stop, limit = o.stop, o.limit
        if stop is not None and not (high > stop if long_ else low < stop):
            return None
        if limit is not None:
            hit = low < limit if long_ else high > limit
            before_stop = hit and (limit < (stop if stop is not None else -np.inf) if long_ else limit > (stop if stop is not None else np.inf))
            if not hit or before_stop:
                return None
            base = stop if stop is not None else bar_open
            return min(base, limit) if long_ else max(base, limit)
        if stop is None:
            return bar_open
        return max(bar_open, stop) if long_ else min(bar_open, stop)

    class _FillAnchored(strategy_cls):  # type: ignore[valid-type, misc]
        def init(self):
            broker = self._broker
            data = broker._data
            orig_process = broker._process_orders

            def _process():
                try:
                    bar_open, high, low = float(data.Open[-1]), float(data.High[-1]), float(data.Low[-1])
                    for o in broker.orders:
                        marks = getattr(o, "_qw_from_fill", None)
                        if not marks or o.parent_trade:
                            continue
                        price = _fill_price(o, bar_open, high, low)
                        if price is None:
                            continue
                        fill = float(broker._adjusted_price(o.size, price))
                        sl, tp = _levels(o.is_long, fill, marks.get("sl"), marks.get("tp"))
                        o._replace(**({"sl_price": sl} if "sl" in marks else {}), **({"tp_price": tp} if "tp" in marks else {}))
                except Exception:
                    pass
                return orig_process()

            broker._process_orders = _process
            super().init()

        def _qw_place(self, long_: bool, place: Any, kwargs: Dict[str, Any]) -> Any:
            sl, tp = kwargs.get("sl"), kwargs.get("tp")
            marks = {k: v for k, v in (("sl", sl), ("tp", tp)) if isinstance(v, FromFill)}
            if marks:
                ref = kwargs.get("limit") or kwargs.get("stop") or float(self.data.Close[-1])
                kwargs["sl"], kwargs["tp"] = _levels(long_, float(ref), sl, tp)
            order = place(**kwargs)
            if marks and order is not None:
                order._qw_from_fill = marks
            return order

        def buy(self, **kwargs: Any) -> Any:
            return self._qw_place(True, super().buy, kwargs)

        def sell(self, **kwargs: Any) -> Any:
            return self._qw_place(False, super().sell, kwargs)

    return _FillAnchored


def _contract_sized_strategy(
    strategy_cls: Any, multiplier: float, fractional: bool = False, cash_leverage: float = 1.0,
    pyramiding: int = 1, fractions_of_equity: bool = False,
) -> Any:
    """Make one unit of `strategy_cls`'s orders equal ONE FUTURES CONTRACT.

    backtesting.py has no notion of a contract multiplier: it prices one unit at
    the raw quote, so an ES trade at 6000 is treated as $6,000 of exposure
    rather than 6000 x $50 = $300,000. Measured on a controlled fixture — one
    long, a +10.00 point move — `self.buy(size=1)` moved a $100,000 account by
    $10.00 where one real contract is worth $500.00. Under-exposure factor:
    exactly 50.0x, the ES multiplier. Every futures backtest therefore
    understated net return, max drawdown, Calmar and the monthly grid by that
    factor, while the prop-firm simulation (which applies the multiplier
    itself) reported the truthful risk — the two disagreed ~22x on one run.

    Prices are deliberately NOT scaled. Generated strategies — the ICT ones in
    particular — use real price levels, tick sizes and point-based stops;
    multiplying the series would silently redefine what "25 points" means and
    corrupt every stop and target. Instead the ORDER SIZE is scaled, which is
    the exact algebraic equivalent: we want account return to be
    (points x multiplier x contracts) / cash, and backtesting.py gives
    (points x units) / cash, so units = contracts x multiplier.

    Fractional sizes (0 < size <= 1) mean "this fraction of equity" in
    backtesting.py, which on a raw-price series buys the wrong notional. They
    are converted to the number of CONTRACTS whose notional equals that
    fraction, then scaled the same way.
   
    Sub-1 multipliers (MBT/MET 0.1, MYM 0.5) cannot be handled by scaling size
    alone: `1 contract x 0.1` is 0.1 units, and backtesting.py reinterprets any
    size in (0, 1) as a FRACTION OF EQUITY, so the order silently became "10% of
    the account" and the contract was never modelled. Both the size and the cash
    are therefore scaled by a common integer K = ceil(1 / multiplier), which
    cancels out of every percentage the product reports:

        return = points x (contracts x multiplier x K) / (cash x K)
               = points x multiplier x contracts / cash

    K is 1 whenever multiplier >= 1, so ordinary contracts are unaffected.

    Cash instruments (multiplier exactly 1.0) are wrapped for TELEMETRY ONLY:
    every size passes through to backtesting.py unchanged, so fills are
    byte-identical to the unwrapped engine. The wrapper exists there to count
    what the native engine does silently — a fractional order too small to fund
    one whole unit is dropped inside `_Broker._process_orders` with no trace,
    which is how "0.1 BTC" produced a blank zero-trade card with no reason
    (V-24, 2026-08-31). The counters let the card say WHY.
    """
    if not math.isfinite(multiplier) or multiplier <= 0:
        return strategy_cls
    # A fractional instrument (crypto spot) is a cash instrument whose engine
    # unit is 1/COIN_UNITS of a coin — see `_unit_scales`.
    fractional = bool(fractional) and multiplier == 1.0
    telemetry_only = multiplier == 1.0 and not fractional

    class _ContractSized(strategy_cls):  # type: ignore[valid-type, misc]
        # ONE scale, used in both directions. Engine units are
        # contracts x multiplier x K; dollars and equity carry K alone.
        _QW_UNIT_SCALE, _QW_CASH_SCALE = _unit_scales(multiplier, fractional)
        # Orders the sizing branch declined, so a zero-trade run can say WHY
        # instead of asserting "the strategy never entered".
        _qw_suppressed_orders = 0
        _qw_min_unit_fills = 0
        # Realized sizing, recorded per fill. Futures are margin instruments:
        # one ES contract is ~$282k of exposure against the $100k default
        # account, so a bare self.buy() is ~2.8x levered and every headline
        # number inherits that. Nothing surfaced it — the comment below claimed
        # the minimum-unit fill "is disclosed as leverage" and no such
        # disclosure existed anywhere in the product.
        _qw_lev_max = 0.0
        _qw_lev_sum = 0.0
        _qw_lev_n = 0
        _qw_contracts_max = 0
        _qw_notional_max = 0.0
        # The fill the leverage maximum was taken AT — its contracts, its
        # notional, and the equity it was divided by.
        #
        # `_qw_notional_max` and `_qw_lev_max` are INDEPENDENT maxima over
        # different fills, and `startingCash` is equity at t=0, a third bar. The
        # card printed all three in one sentence — "1 contract ~ $501,015
        # notional on a $100,000 account - 1.25x leverage" - and 501,015 /
        # 100,000 is 5.01, so any reader who did the division got a different
        # answer than the one in bold. Measured on all five strategies in the
        # 2026-08-04 re-measurement: naive ratio vs printed 3.81/1.46,
        # 3.80/2.11, 3.81/6.51, 3.40/1.64, 5.01/1.25. Nothing was wrong with
        # the leverage figure; the sentence just paired it with a denominator it
        # had not used. These three are one coherent snapshot, so a sentence
        # built from them divides out to exactly `maxAtEntry`.
        _qw_lev_max_contracts = 0
        _qw_lev_max_notional = 0.0
        _qw_lev_max_equity = 0.0
        # Requested sizing, recorded per ORDER SUBMISSION. This is what the
        # `_qw_lev_*` fields above used to measure: all three old call sites
        # sat in the sizing wrapper, which runs when a size is COMPUTED, before
        # the broker decides whether the order can be filled at all. A run that
        # requested 80 ES contracts recorded "313x held" while the margin model
        # rejected every order and zero trades executed (V-10/V-23,
        # 2026-08-31). Requested and realized are now separate ledgers: the
        # `_qw_req_*` snapshot reconciles the same way the realized one does
        # (notional / equity at the max-requested submission == the ratio), so
        # a zero-fill run can state what was ASKED without wording it as held.
        _qw_req_n = 0
        _qw_req_market_n = 0
        _qw_req_max_lev = 0.0
        _qw_req_max_contracts = 0
        _qw_req_max_notional = 0.0
        _qw_req_max_equity = 0.0
        # Fractional cash-instrument orders too small to fund one whole unit.
        # The native engine drops these inside `_process_orders` without a
        # trace; predicted here at submission from the same floor arithmetic.
        _qw_sub_unit_requests = 0
        _qw_sub_unit_max_frac = 0.0
        _qw_sub_unit_unit_price = 0.0
        # Entry orders the BROKER decided, for every instrument (round 83, P1).
        # A QQQ 5m opening-range strategy sized "1% risk, capped at 4x equity"
        # filled 14 of the entries it placed over 190,195 bars: the library
        # cancels an order worth more than the cash it can margin, silently, in
        # `_process_orders`, and a cash run with fills carried no ledger at all
        # — so the card blamed "an unstated constant" and scaled a 0.98× run to
        # 4×. Counted where the library decides, in the `_process_orders` hook
        # installed in `init()`. `_qw_opens` counts every `_open_trade` call.
        _qw_opens = 0
        _qw_entry_orders = 0
        _qw_cash_rejected = 0
        _qw_subunit_rejected = 0
        _qw_cash_rejected_dates: Optional[List[str]] = None
        # Round 84 (P7, P2, P3, P9, P11): what happened to the entry orders the
        # broker never decided inside the data. backtesting.py ends a run by
        # running the broker once more "to handle orders placed in the last
        # strategy iteration": an entry queued on the last bar opened there,
        # after the data, and was never closed — in no trade list, yet counted
        # as filled (P7: filled 14 beside 13 trades). It no longer opens: see
        # `_qw_process`. And an entry cancelled by the strategy, replaced under
        # exclusive orders, or still waiting at the end was in `requested` and
        # nowhere else. `_qw_submitted` counts entry orders the broker
        # accepted; `_qw_next_len` is the bar count the last `next()` saw, so
        # the pass after the data is recognisable.
        _qw_submitted = 0
        _qw_next_len = -1
        # Round 98 (Defect 1): under exclusive orders, an entry placed while a
        # trade in its own direction is open closes that trade (backtesting.py
        # `new_order`): a strategy that "adds a unit" re-opens its position, and
        # its trades are not its positions. Counted where the library does it,
        # unless the code had already closed that trade itself. Above one entry
        # per direction there is no such close; instead the two-sided wrapper is
        # not installed, so the bars on which the code had a waiting entry on
        # each side (both kept) are counted. Telemetry only: no fill changes.
        _qw_same_side_replaced = 0
        _qw_two_sided_bars: Optional[set] = None
        # A Pine script's pyramiding and sizing, acknowledged in `orderFills`
        # so the app claims them only when this engine applied them.
        _QW_PYRAMIDING = max(1, int(pyramiding))
        _QW_FRACTIONS_OF_EQUITY = bool(fractions_of_equity)

        def _qw_admit_entry(self, long_: bool) -> bool:
            """TradingView's `strategy.entry` under pyramiding (2026-09-30, T1).

            With exclusive orders every entry closes the open trade, so a
            script's second entry in the same direction closed its first and
            reopened it: 330 of 454 trades on a pyramiding=3 script closed on
            the next entry's bar. Above 1 the engine runs without exclusive
            orders and this is the rule instead: an entry beyond the limit in
            one direction is ignored; one against the position closes it
            first, then opens in full (the library alone would only net it).
            """
            if self._QW_PYRAMIDING <= 1:
                return True
            try:
                held = sum(1 for t in self.trades if t.is_long == long_)
                pending = sum(1 for o in self.orders if not o.parent_trade and (o.size > 0) == long_)
                if held + pending >= self._QW_PYRAMIDING:
                    return False
                for t in list(self.trades):
                    if t.is_long != long_:
                        t.close()
            except Exception:
                pass
            return True

        def _qw_of_equity(self, size: float, long_: bool) -> float:
            """A fraction of EQUITY, as backtesting.py's fraction.

            backtesting.py sizes a fraction on `margin_available x leverage`,
            where TradingView's percent_of_equity is of equity: at a script's
            4x margin, 100% of equity bought 4x its equity, and a pyramided
            add bought its share of what the first entry left. Converted at
            submission; the opposite side is closed before the fill, and under
            exclusive orders so is the same side, so only a pyramided entry's
            own side is still holding margin then.
            """
            try:
                held = (
                    sum(float(t.value) for t in self.trades if t.is_long == long_) / cash_leverage
                    if self._QW_PYRAMIDING > 1 else 0.0
                )
                if cash_leverage == 1.0 and held == 0.0:
                    return size
                equity = float(super().equity)
                available = equity - held
                if equity <= 0 or available <= 0:
                    return size
                return min(0.9999, size * equity / (cash_leverage * available))
            except Exception:
                return size

        def _qw_record_request(self, contracts: int, price: float) -> None:
            """Record the exposure an order ASKED for, at submission."""
            try:
                equity_real = float(super().equity) / self._QW_CASH_SCALE
                notional = float(contracts) * float(price) * multiplier
                if equity_real > 0 and math.isfinite(notional):
                    lev = notional / equity_real
                    if math.isfinite(lev):
                        self._qw_req_n = self._qw_req_n + 1
                        if lev > self._qw_req_max_lev:
                            self._qw_req_max_lev = lev
                            self._qw_req_max_contracts = _unit_count(contracts)
                            self._qw_req_max_notional = notional
                            self._qw_req_max_equity = equity_real
            except Exception:
                # Sizing telemetry must never be able to fail a backtest.
                pass

        def _qw_record_fill(self, contracts: int, price: float, equity_before=None) -> None:
            """Record the exposure a fill actually took on.

            Called ONLY from the `_open_trade` broker hook installed in
            `init()` — the one function every genuinely new position passes
            through — never from the sizing wrapper. An order the broker
            removed for insufficient margin therefore no longer appears here.
            `equity_before` is the broker equity read before the trade was
            appended (see the hook); the post-append read is the fallback only.
            """
            try:
                raw_equity = equity_before if equity_before is not None else float(super().equity)
                equity_real = float(raw_equity) / self._QW_CASH_SCALE
                notional = float(contracts) * float(price) * multiplier
                if equity_real > 0 and math.isfinite(notional):
                    lev = notional / equity_real
                    if math.isfinite(lev):
                        if lev > self._qw_lev_max:
                            self._qw_lev_max = lev
                            self._qw_lev_max_contracts = _unit_count(contracts)
                            self._qw_lev_max_notional = notional
                            self._qw_lev_max_equity = equity_real
                        self._qw_lev_sum = self._qw_lev_sum + lev
                        self._qw_lev_n = self._qw_lev_n + 1
                        self._qw_contracts_max = max(self._qw_contracts_max, _unit_count(contracts))
                        self._qw_notional_max = max(self._qw_notional_max, notional)
            except Exception:
                # Sizing telemetry must never be able to fail a backtest.
                pass

        def init(self):
            # Realized exposure is read off the broker, not the order API:
            # `_open_trade` is called exactly once per new position (including
            # the remainder of a reversal), and never for an order the broker
            # dropped for insufficient margin. Instance-level, chained — the
            # exit-reason wrapper installs its own `_open_trade` hook the same
            # way and the two compose in either order.
            broker = self._broker
            orig_open = broker._open_trade

            def _qw_open(price, size, sl, tp, time_index):
                # Round 33 (P1, 2026-09-07): equity was read AFTER `orig_open`
                # appended the trade, and `_Broker.equity` marks every open
                # trade to the bar's last price — so the denominator already
                # carried the new position's own first move. On the P1 card
                # that read $97,930.34 against $100,020.46 going into the
                # entry: exactly the trade's -$2,090.13, and a ratio of 8.03x
                # for a true 7.86x, under a banner saying "the equity the
                # account held at that moment". Leverage AT ENTRY is notional
                # over the equity the account carried INTO the fill, which is
                # also what `_qw_record_request` measures, so the two ledgers
                # now agree on the same entry.
                try:
                    equity_before = float(super(type(self), self).equity)
                except Exception:
                    equity_before = None
                orig_open(price, size, sl, tp, time_index)
                self._qw_opens += 1
                try:
                    contracts = abs(float(size)) / self._QW_UNIT_SCALE
                    self._qw_record_fill(_unit_count(contracts), float(price), equity_before)
                except Exception:
                    pass

            broker._open_trade = _qw_open

            # Entry orders the broker DECIDED this bar: every one it removed
            # from the queue in the pass. One it removed without opening a
            # trade did not fill — backtesting.py 0.3.3 drops an entry for
            # exactly two reasons there: a fraction of equity that floors to
            # zero units, and an order worth more than the cash (or, on a
            # futures run, the initial margin) available. The server runs with
            # exclusive_orders=True, so at most one entry order per side is
            # pending (two only as a same-bar two-sided pair, whose sibling a
            # fill cancels — not counted here), and the one removed without an
            # open is that order. Installed on top
            # of the fill-bar wrapper; the library's own re-entry for a market
            # parent's bracket is not a second decision and is not counted.
            orig_process = broker._process_orders
            depth = [0]
            data = broker._data

            def _qw_process():
                if depth[0]:
                    return orig_process()
                # The pass after the data (no next() followed it) re-runs the
                # last bar. An entry queued by that bar's next() filled there at
                # the bar's OPEN — before the close its signal read — and was
                # marked to the close: the account moved by units × (close −
                # open) while the trade list never saw the position (coverage
                # audit v3, M-01). Held out of the pass, it stays in the queue,
                # pending at the end; exits and the end-of-data closes still run.
                held = []
                if len(data) == self._qw_next_len:
                    held = [o for o in broker.orders if not o.parent_trade]
                    for o in held:
                        broker.orders.remove(o)
                entries = [o for o in broker.orders if not o.parent_trade]
                opens_before = self._qw_opens
                depth[0] += 1
                try:
                    return orig_process()
                finally:
                    depth[0] -= 1
                    broker.orders.extend(held)
                    try:
                        # A two-sided entry's sibling cancelled when the other side
                        # filled was never decided (`_oco_entry_strategy`).
                        removed = [
                            o for o in entries
                            if o not in broker.orders and not getattr(o, "_qw_oco_cancelled", False)
                        ]
                        self._qw_entry_orders += len(removed)
                        for o in removed[self._qw_opens - opens_before:]:
                            if -1 < float(o.size) < 1:
                                self._qw_subunit_rejected += 1
                                continue
                            self._qw_cash_rejected += 1
                            if self._qw_cash_rejected_dates is None:
                                self._qw_cash_rejected_dates = []
                            if len(self._qw_cash_rejected_dates) < 5:
                                self._qw_cash_rejected_dates.append(str(data.index[-1]))
                    except Exception:
                        # Order telemetry must never be able to fail a backtest.
                        pass

            broker._process_orders = _qw_process

            orig_new_order = broker.new_order

            def _qw_new_order(*a, **kw):
                # Round 98 (Defect 1): read before the library closes anything.
                replaces = False
                two_sided = False
                if kw.get("trade") is None:
                    try:
                        size = float(a[0] if a else kw.get("size"))
                        long_ = size > 0
                        if getattr(broker, "_exclusive_orders", False):
                            closing = {
                                id(o.parent_trade) for o in broker.orders
                                if o.parent_trade is not None and not o.limit and not o.stop
                            }
                            replaces = any(t.is_long == long_ and id(t) not in closing for t in broker.trades)
                        else:
                            limit = a[1] if len(a) > 1 else kw.get("limit")
                            stop = a[2] if len(a) > 2 else kw.get("stop")
                            two_sided = bool(limit or stop) and any(
                                not o.parent_trade and (o.limit or o.stop) and o.is_long != long_
                                for o in broker.orders
                            )
                    except Exception:
                        # Order telemetry must never be able to fail a backtest.
                        replaces = two_sided = False
                order = orig_new_order(*a, **kw)
                if order is not None and kw.get("trade") is None:
                    self._qw_submitted += 1
                    if replaces:
                        self._qw_same_side_replaced += 1
                    if two_sided:
                        if self._qw_two_sided_bars is None:
                            self._qw_two_sided_bars = set()
                        self._qw_two_sided_bars.add(len(data))
                return order

            broker.new_order = _qw_new_order
            super().init()

        def next(self):
            self._qw_next_len = len(self.data)
            return super().next()

        def _qw_units(self, size: float, long_: bool = True) -> float:
            if size is None:
                return size
            if telemetry_only or fractional:
                if self._QW_FRACTIONS_OF_EQUITY and 0 < size < 1:
                    size = self._qw_of_equity(size, long_)
                # Cash instrument: the native engine's sizing is correct, so
                # a FRACTION passes through UNCHANGED and the library sizes it
                # at the fill — in whole shares, or, when fractional, in units
                # of 1/COIN_UNITS of a coin against a cash balance carrying the
                # same factor. Only the ledger is new. The floor below mirrors
                # `_Broker._process_orders`' own conversion (equity x fraction
                # // price), predicted at submission because the broker's
                # silent drop leaves nothing to observe.
                scale = self._QW_UNIT_SCALE
                try:
                    price = float(self.data.Close[-1])
                    if 0 < size < 1 and price > 0:
                        affordable = math.floor(float(super().equity) * cash_leverage * size / price)
                        if affordable < 1:
                            self._qw_sub_unit_requests += 1
                            self._qw_sub_unit_max_frac = max(
                                self._qw_sub_unit_max_frac, float(size)
                            )
                            self._qw_sub_unit_unit_price = price / scale
                        self._qw_record_request(affordable / scale, price)
                    else:
                        self._qw_record_request(float(size), price)
                except Exception:
                    pass
                if fractional and not 0 < size < 1:
                    # An absolute size is COINS, fractions allowed: 1.59 BTC.
                    return float(round(float(size) * scale))
                return size
            scale = self._QW_UNIT_SCALE
            # backtesting.py: 0 < size < 1 is a FRACTION of available liquidity;
            # size >= 1 is an absolute unit count. `<= 1` here misread the very
            # common `self.buy(size=1)` - one contract - as "100% of equity",
            # which on MES turned 1 contract into 3.
            if 0 < size < 1:
                price = float(self.data.Close[-1])
                notional = price * scale
                if notional <= 0:
                    return size
                # `self.equity` is K-inflated in engine terms, which is exactly
                # the basis `notional` is expressed in, so the K cancels here.
                contracts = math.floor((float(super().equity) * size) / notional)
                if contracts < 1:
                    # One contract is the smallest tradeable unit. Refusing
                    # outright made `self.buy()` - the documented "100% of
                    # equity" idiom, and the generator's default - produce ZERO
                    # trades on ES/NQ/YM/RTY/GC, reported as "the strategy never
                    # entered" when in fact the order was suppressed here. A
                    # near-full-equity request takes the minimum unit and is
                    # disclosed as leverage; a genuinely small fraction that
                    # cannot afford one contract still declines.
                    if size >= 0.9:
                        self._qw_min_unit_fills += 1
                        self._qw_record_request(1, price)
                        return scale
                    # A suppressed order was still an order the strategy ASKED
                    # for, and it is the very case the sub-unit fields exist to
                    # substantiate. Round 20 (P2): a card read
                    # `suppressedOrders: 285` beside `ordersRequested: 0`,
                    # `subUnitRequests: 0`, `subUnitMaxFraction: 0` and
                    # `subUnitUnitPrice: 0`, while its own warning and prose
                    # said "285 orders requested less than one whole unit" —
                    # so the correct diagnosis could not be checked against the
                    # card built to carry it. Only the fraction path below
                    # recorded these; the whole-unit path did not.
                    self._qw_sub_unit_requests += 1
                    self._qw_sub_unit_max_frac = max(self._qw_sub_unit_max_frac, float(size))
                    self._qw_sub_unit_unit_price = notional
                    self._qw_record_request(0, price)
                    self._qw_suppressed_orders += 1
                    return 0.0
                self._qw_record_request(int(contracts), price)
                return contracts * scale
            try:
                self._qw_record_request(int(round(float(size))), float(self.data.Close[-1]))
            except Exception:
                pass
            units = float(size) * scale
            # `size x 0.1 x 10` is not float-exact (3*0.1*10 = 3.0000000000000004)
            # and backtesting.py asserts round(size) == size, so 45 of the first
            # 200 whole-number sizes crashed the entire run on MBT/MET with
            # "size must be a positive fraction of equity, or a positive whole
            # number of units" - nonsense to a user who passed 3.
            nearest = round(units)
            return float(nearest) if abs(units - nearest) < 1e-6 else units

        def _qw_count_market(self, kwargs: Dict[str, Any]) -> None:
            # Market submissions, counted so the card can reason about a
            # zero-fill run: a market order has exactly one way not to fill
            # (the margin check), where a limit/stop may simply never trigger.
            if kwargs.get("limit") is None and kwargs.get("stop") is None:
                self._qw_req_market_n += 1

        def buy(self, *, size: float = .9999, **kwargs):  # type: ignore[override]
            if not self._qw_admit_entry(True):
                return None
            units = self._qw_units(size, True)
            if not units:
                return None
            self._qw_count_market(kwargs)
            return super().buy(size=units, **kwargs)

        def sell(self, *, size: float = .9999, **kwargs):  # type: ignore[override]
            if not self._qw_admit_entry(False):
                return None
            units = self._qw_units(size, False)
            if not units:
                return None
            self._qw_count_market(kwargs)
            return super().sell(size=units, **kwargs)

        @property
        def equity(self) -> float:  # type: ignore[override]
            """Account equity in REAL dollars.

            The engine holds cash x K so that sub-1 multipliers can be expressed
            as whole units. Strategy code must never see that: risk-based sizing
            (`self.equity * 0.01 / stop_distance`) read a 10x account on MBT and
            bought 10x the contracts.
            """
            return float(super().equity) / self._QW_CASH_SCALE

        @property
        def position(self):  # type: ignore[override]
            """Position in CONTRACTS, with P&L in real dollars.

            `.size` divided by `multiplier` alone, but engine units are
            contracts x multiplier x K - so on MBT (K=10) a 1-contract position
            reported 10, reintroducing the very double-application this proxy
            exists to prevent, for exactly the contracts the K-scale was added
            to support. `.pl` needs K stripped for the same reason.
            """
            if telemetry_only:
                # Cash instrument: units already ARE positions and K is 1, so
                # hand back the native object untouched — the proxy would be
                # identity math through a different type.
                return super().position
            return _ContractPosition(super().position, self._QW_UNIT_SCALE, self._QW_CASH_SCALE)
    return _ContractSized


def _cost_charged_strategy(strategy_cls: Any, entry_frac: float, exit_frac: float, per_fill_price: float = 0.0, per_fill_usd: float = 0.0, cash_scale: float = 1.0) -> Any:
    """Charge trading costs to CASH, at fill time, instead of into the fill price.

    backtesting.py 0.3.3 models its `commission` by adjusting the ENTRY fill:
    `_adjusted_price` moves the recorded entry a fraction against the trader and
    every exit closes at the raw market price, so the cost shows up as a phantom
    price move on the entry leg. That is invisible to most consumers — until a
    strategy anchors its bracket to `trade.entry_price`, which is the ADJUSTED
    fill. A long's stop at `entry_price - d` then sits `d` below a price that is
    already `c` above the market, the stop fills exactly `d` below the adjusted
    entry, and the trade's P&L is `-d` and nothing else: the cost has been
    cancelled by the anchoring. Only market/signal exits ever paid it.

    Round 34 (P3, 2026-09-07) measured it on a bracket strategy with 10bp of
    modelled cost: final equity 0.6843 against 0.6948 with NO cost and 0.4670
    with the cost charged on every trade. The card said costs were modelled and
    the account paid roughly a tenth of them.

    So the engine now runs with `commission=0.0` — raw fills, brackets anchored
    to real prices — and the two hooks below debit `broker._cash` directly:
    `entry_frac` (round-turn commission + one side of slippage) on the entry
    notional and `exit_frac` (the other side of slippage) on the exit notional.
    Cash is what the equity curve, the drawdown and `Return [%]` are built
    from, so every headline figure carries the cost regardless of how the trade
    closed. `_reduce_trade` closes a sized copy through `_close_trade`, so a
    partial exit is charged on the part that closed.

    Instance-level and chained like the sibling wrappers; the charge lands AFTER
    the delegated call so `_qw_open`'s equity-before-fill reading stays
    uncharged (leverage at entry is measured on the equity carried INTO the
    fill).

    `per_fill_price` is a cost stated in PRICE rather than as a fraction — a
    spread in pips (round 81, P2: "count a 1-pip spread" was never charged,
    because a pip needs the price to become a fraction and the card may not
    show the rate). Here the price is in hand: each fill debits units x that
    offset, the same arithmetic as a price move against the position, so it
    scales with engine units exactly as P&L does.

    `per_fill_usd` (round 98, P1: "$1 per order") is a flat fee in US dollars on
    every fill, whatever its size: each fill debits it times `cash_scale` — the
    factor the run's cash is scaled by (`_unit_scales`), so it is that many
    dollars on every instrument. A close that ends several open trades at once
    (pyramided entries) is one fill per trade here, as every per-fill charge is.
    """
    entry_frac = max(0.0, float(entry_frac))
    exit_frac = max(0.0, float(exit_frac))
    per_fill_price = float(per_fill_price) if math.isfinite(float(per_fill_price)) and per_fill_price > 0 else 0.0
    per_fill_usd = float(per_fill_usd) if math.isfinite(float(per_fill_usd)) and per_fill_usd > 0 else 0.0
    flat = per_fill_usd * (float(cash_scale) if math.isfinite(float(cash_scale)) and cash_scale > 0 else 1.0)
    if entry_frac == 0.0 and exit_frac == 0.0 and per_fill_price == 0.0 and flat == 0.0:
        return strategy_cls

    class _CostCharged(strategy_cls):  # type: ignore[valid-type, misc]
        def init(self):
            broker = self._broker
            orig_open = broker._open_trade
            orig_close = broker._close_trade

            def _open(price, size, sl, tp, time_index):
                orig_open(price, size, sl, tp, time_index)
                broker._cash -= abs(float(size)) * (float(price) * entry_frac + per_fill_price)
                if flat:
                    broker._cash -= flat

            def _close(trade, price, time_index):
                size = abs(float(getattr(trade, "size", 0.0) or 0.0))
                out = orig_close(trade, price, time_index)
                broker._cash -= size * (float(price) * exit_frac + per_fill_price)
                if flat:
                    broker._cash -= flat
                return out

            broker._open_trade = _open
            broker._close_trade = _close
            super().init()

    _CostCharged.__name__ = getattr(strategy_cls, "__name__", "Strategy")
    return _CostCharged


def _borrow_charged_strategy(strategy_cls: Any, rate_per_year: float, sink: List[Tuple[float, float]]) -> Any:
    """Charge the stock-borrow fee a SHORT pays (D181 P11, beta.shorting), to CASH, as each short closes.

    The kit's carry formula (quantwright/costs.py `Costs.carry`, K4b), so the server and the kit charge borrow the same
    way: entry notional x the annual rate x calendar days held / 365, days held being the fractional calendar days from
    the entry bar's time to the exit bar's. A long pays nothing. A partial close (`_reduce_trade` closes a sized copy)
    pays on the part that closed. The debit lands after the delegated close, as `_cost_charged_strategy`'s exit charge.

    `sink` gets, in close order (the order of `_broker.closed_trades` and the `_trades` rows), the fee each close paid:
    (as a fraction of its entry notional, in engine cash): (rate x days / 365, units x entry x that) on a short, (0, 0)
    on a long. A rate of 0 returns the class
    untouched, so a run that asks for no borrow is the run it was before, byte for byte.
    """
    rate = float(rate_per_year) if math.isfinite(float(rate_per_year)) and rate_per_year > 0 else 0.0
    if rate == 0.0:
        return strategy_cls

    class _BorrowCharged(strategy_cls):  # type: ignore[valid-type, misc]
        def init(self):
            broker = self._broker
            orig_close = broker._close_trade

            def _close(trade, price, time_index):
                size = float(getattr(trade, "size", 0.0) or 0.0)
                entry_price = float(getattr(trade, "entry_price", 0.0) or 0.0)
                index = broker._data.index
                days = (pd.Timestamp(index[time_index]) - pd.Timestamp(index[trade.entry_bar])).total_seconds() / 86400.0
                out = orig_close(trade, price, time_index)
                frac = rate * max(0.0, days) / 365.0 if size < 0 else 0.0
                paid = abs(size) * entry_price * frac
                if paid:
                    broker._cash -= paid
                sink.append((frac, paid))
                return out

            broker._close_trade = _close
            super().init()

    _BorrowCharged.__name__ = getattr(strategy_cls, "__name__", "Strategy")
    return _BorrowCharged


def _dividend_credited_strategy(strategy_cls: Any, by_bar: Dict[int, float], ledger: List[Tuple[int, float]]) -> Any:
    """Credit each cash dividend to the position held INTO its ex-date (C5).

    The holder of record is whoever holds the share at the close of the session
    before the ex-date. The stock then opens without the dividend, about that
    much lower, and a price-only run booked the drop as a loss with no income
    beside it. So at the START of each ex-date bar, before any of that bar's
    orders fill, cash moves by units held x the dividend: a long receives it, a
    short pays it to the lender (the borrow fee is still not modelled). An
    order filling at the ex-date's open bought the stock without its dividend
    and gets nothing; a position sold there was held overnight and keeps it.

    Fills stay at the prices that traded. The alternative, running on the
    vendor's dividend-adjusted series, moves every earlier price by every later
    dividend (SPY's 2016 sessions sit 16% below what printed, measured
    2026-10-12 on Tiingo's series) and changes each time a new one is paid, so
    a fill, a stop, a share count and a price level in the rules would all be
    on prices that never traded. Credited in cash, the signals and fills of a
    total-return run are the price-return run's, and the difference between
    the two is the dividends.

    Hooked on the broker INSTANCE like the other cash hooks, and once per bar
    however often the library and `_fill_bar_exit_strategy` re-enter
    `_process_orders` (backtesting.py also passes over the last bar twice).
    Each credit is recorded in `ledger` as (bar, cash) for the run's aggregate;
    the ledger itself never leaves the engine.
    """
    if not by_bar:
        return strategy_cls

    class _DividendCredited(strategy_cls):  # type: ignore[valid-type, misc]
        def init(self):
            broker = self._broker
            inner = broker._process_orders
            done: set = set()

            def _process():
                i = len(broker._data) - 1
                amount = by_bar.get(i)
                if amount is not None and i not in done:
                    done.add(i)
                    units = sum(float(t.size) for t in broker.trades)
                    if units:
                        cash = units * amount
                        broker._cash += cash
                        ledger.append((i, cash))
                return inner()

            broker._process_orders = _process
            super().init()

    _DividendCredited.__name__ = getattr(strategy_cls, "__name__", "Strategy")
    return _DividendCredited


def _dividends_by_bar(items: Optional[List[Any]], n_bars: int) -> Dict[int, float]:
    """The request's dividends as {bar: amount}, inside the frame; two on one bar add."""
    out: Dict[int, float] = {}
    for d in items or []:
        b = int(d.bar)
        if 0 <= b < n_bars:
            out[b] = out.get(b, 0.0) + float(d.amount)
    return out


def _held_dividend(by_bar: Dict[int, float], entry_idx: int, exit_idx: int) -> float:
    """Dividends per unit a trade was paid: the ex-dates after its entry bar, up to its exit bar.

    Exactly the bars `_dividend_credited_strategy` credited it on: open at the
    start of bar x means it filled on an earlier bar and closes on x or later.
    """
    return sum(a for b, a in by_bar.items() if entry_idx < b <= exit_idx)


def _fill_bar_resolution(
    kind: str, is_long: bool, fill: float, bar_open: float,
    sl: Optional[float], sl_hit: bool, tp_hit: bool,
) -> Optional[str]:
    """What the bar a limit/stop entry filled on proves about its own SL/TP.

    "now"   — the order of events is certain: act on the bar.
    "defer" — the bar reached a level at a moment it cannot place relative to
              the fill, so the level is checked from the next bar (the
              library's behaviour), and the trade is counted and disclosed.
    None    — neither level was reached on the fill bar.

    A bar is a path from its open through its high and low. Filled AT the open
    (the bar opened through the entry level), every move of the bar came after
    the fill. Otherwise:

      LIMIT, long: the limit sits below the open and the stop below the limit,
        so price passes the fill before it can reach the stop — a stop reached
        on this bar was reached AFTER the fill. The target sits above the fill
        and may have traded before price came down to it: ambiguous.
      STOP, long: the mirror. Price was below the trigger until the fill, so a
        target above it was reached AFTER the fill; a stop below the trigger
        may have traded before it. With both reached the exit on this bar is
        certain and the pessimistic stop-first rule picks it — unless the bar
        OPENED beyond the stop, where the library would book the stop at the
        open, a price reached before the fill.
      STOP-LIMIT: the library prices the fill at min(stop, limit), not at a
        point on the path, so nothing about its order of events is certain.

    Shorts are the mirror of each. Hits are the library's own strict tests
    (`low < stop`, `high > limit`), so an exact touch reaches nothing here
    either.
    """
    if not (sl_hit or tp_hit):
        return None
    if kind != "stop-limit" and fill == bar_open:
        return "now"
    if kind == "limit":
        return "now" if sl_hit else "defer"
    if kind == "stop":
        opened_beyond_stop = sl is not None and (bar_open < sl if is_long else bar_open > sl)
        return "now" if tp_hit and not (sl_hit and opened_beyond_stop) else "defer"
    return "defer"


def _fill_bar_exit_strategy(strategy_cls: Any) -> Any:
    """Act on a stop the bar of a limit/stop entry certainly reached after its fill.

    backtesting.py 0.3.3 `_Broker._process_orders` creates a new trade's SL/TP
    orders inside the same pass that fills its parent, and only a MARKET parent
    sets `reprocess_orders`, so only a market entry has its bracket checked on
    the bar it fills. For a limit or stop parent the library warns (issue #119:
    "the affected SL/TP order will instead be executed on the next (matching)
    price/bar") and defers both levels a bar — even when the bar's own geometry
    says which came first (see `_fill_bar_resolution`).

    Round 81 measured what that deferral did on real ICT limit entries: P1 had
    18 of 216 trades misbooked — one at -10.79R on a 1R stop, filled at the
    next bar's open after the fill bar had already traded through the stop, and
    one booked "target +2R" whose fill bar hit the stop and never reached the
    target. P3 had 10 certain cases (2 booked as wins, one -5.11R), P4 had 4
    (worst -6.41R). The card blamed a bracket "attached AFTER the fill" on code
    that passed `sl=`/`tp=`, and the stop warnings called the tail "gaps".

    Fixed here, not in site-packages: the broker's `_process_orders` is wrapped
    on the INSTANCE, like every other broker hook in this file, so the library
    stays pinned and unmodified. After the library's own pass, the trades that
    pass opened from a limit/stop parent are resolved by geometry; for the
    certain ones the library's `_process_orders` runs a second time with the
    uncertain trades' contingent orders held back, so the stop fills exactly as
    any other bracket exit does (at the level, or at the open of a bar that
    opened beyond it) and the stop-before-target tie rule is the library's own
    queue order. The second pass cannot fill anything else: entry orders are
    held back from it too (each was filled, refused or not reached in the first
    pass; holding them back keeps that answer), and every older contingent
    order already failed the same test against the same bar.

    Each such trade is tagged `_qw_fill_bar` ("checked" or "deferred"), which
    the adapter publishes per row and counts, so a deferral is disclosed rather
    than silent.
    """

    class _FillBarExits(strategy_cls):  # type: ignore[valid-type, misc]
        def init(self):
            broker = self._broker
            library_pass = broker._process_orders
            nested = [0]

            def _process():
                # The library re-enters `_process_orders` for a market parent's
                # bracket; that inner pass is the library's business alone.
                if nested[0]:
                    return library_pass()
                nested[0] += 1
                try:
                    _process_with_fill_bar(broker, library_pass)
                finally:
                    nested[0] -= 1

            broker._process_orders = _process
            super().init()

    _FillBarExits.__name__ = getattr(strategy_cls, "__name__", "Strategy")
    return _FillBarExits


def _process_with_fill_bar(broker: Any, library_pass: Any) -> None:
    data = broker._data
    bar_open, high, low = float(data.Open[-1]), float(data.High[-1]), float(data.Low[-1])
    # Read BEFORE the pass: a stop entry's trigger is erased the moment it
    # fires (`order._replace(stop_price=None)`).
    entries = [(o, o.limit, o.stop) for o in broker.orders if not o.parent_trade]
    before = {id(t) for t in broker.trades}
    library_pass()

    now: List[Any] = []
    deferred: List[Any] = []
    for t in broker.trades:
        if id(t) in before:
            continue
        # The entry order this trade came from. The server runs with
        # exclusive_orders=True, so at most one entry order per side is ever
        # pending (a two-sided pair's sibling is cancelled when one side fills).
        parent = next(
            (e for e in entries
             if e[0] not in broker.orders and e[0].is_long == t.is_long
             and e[0].sl == t.sl and e[0].tp == t.tp),
            None,
        )
        if parent is None or (parent[1] is None and parent[2] is None):
            continue  # a market entry: the library already checked its bracket
        kind = "stop-limit" if parent[1] is not None and parent[2] is not None else (
            "limit" if parent[1] is not None else "stop")
        sl, tp = t.sl, t.tp
        long_ = t.is_long
        sl_hit = sl is not None and (low < sl if long_ else high > sl)
        tp_hit = tp is not None and (high > tp if long_ else low < tp)
        verdict = _fill_bar_resolution(kind, long_, float(t.entry_price), bar_open, sl, sl_hit, tp_hit)
        if verdict is None:
            continue
        t._qw_fill_bar = "checked" if verdict == "now" else "deferred"
        (now if verdict == "now" else deferred).append(t)

    if not now:
        return
    held_ids = {id(t) for t in deferred}
    queue = list(broker.orders)
    # Entries are held back too: the first pass filled, refused or did not reach
    # each one, and a stop-limit it triggered but refused has lost its stop price,
    # so run again it would fill here at a limit the library refused.
    held = {id(o) for o in queue if o.parent_trade is None or id(o.parent_trade) in held_ids}
    broker.orders[:] = [o for o in queue if id(o) not in held]
    try:
        library_pass()
    finally:
        remaining = {id(o) for o in broker.orders}
        queued = {id(o) for o in queue}
        # An order this pass created stays, after the queue it came from. None is
        # created today (only an entry's fill creates orders); kept rather than
        # asserted, so a later hook that does cannot drop a stop or fail a run.
        created = [o for o in broker.orders if id(o) not in queued]
        broker.orders[:] = [o for o in queue if id(o) in held or id(o) in remaining] + created


def _bracket_guard_strategy(strategy_cls: Any) -> Any:
    """Refuse incoherent bracket orders instead of letting the engine raise.

    backtesting.py validates every bracket in `_Broker.new_order`:

        long:  (sl or -inf) < (limit or stop or last_price) < (tp or inf)

    and raises ValueError when it does not hold. That exception escapes the whole
    run, so ONE bad signal on bar 40,000 discards the entire backtest. The
    2026-08-07 pre-launch pass lost run after run to it, and the user was shown
    the raw Python text:

        ValueError: Long orders require: SL (5668.25) < LIMIT (5669.047955) < TP (5669.0)
        ValueError: Long orders require: SL (5779.5) < LIMIT (5775.55825) < TP (5799.75)

    Why generated strategies hit it: ICT entries are LEVELS — a fair-value-gap
    midpoint, a 62-79% OTE retracement, an order-block boundary — so the entry
    price is not tick-aligned (5669.047955), while the stop and target get
    snapped to the tick grid. A target rounded to 5669.0 then sits BELOW its own
    entry. The second example is a plainer bug: the order-block low used as a
    stop is 4 points ABOVE a long entry.

    We do NOT reprice. A long whose take-profit is at or below its entry (or
    whose stop is at or above it) is not a trade with a slightly wrong level —
    it is incoherent in either direction, and nudging it to the far side of the
    entry would invent a trade the strategy never described. Silently improving
    a broken signal into a working one is the exact failure this product exists
    to avoid. So the order is SKIPPED and COUNTED, and the count is reported to
    the caller, which discloses it on the card and in the prose. A run that
    skipped signals says so; it never quietly becomes a different strategy.
    """

    class _BracketGuarded(strategy_cls):  # type: ignore[valid-type, misc]
        # Read off the INSTANCE at the end of the run (see _sizing_payload for
        # why class-level counters read back as 0).
        _qw_bracket_skipped = 0
        _qw_bracket_examples: List[str] = []

        def _qw_check_bracket(self, is_long: bool, kwargs: Dict[str, Any]) -> bool:
            """True when the order may proceed; False when it must be skipped."""
            sl = kwargs.get("sl")
            tp = kwargs.get("tp")
            if sl is None and tp is None:
                return True
            limit = kwargs.get("limit")
            stop = kwargs.get("stop")
            # Mirror the broker's own reference price exactly.
            if limit is not None:
                ref = float(limit)
            elif stop is not None:
                ref = float(stop)
            else:
                try:
                    ref = float(self.data.Close[-1])
                except Exception:
                    return True
            if not math.isfinite(ref):
                return True

            lo = float(sl) if sl is not None else (-math.inf if is_long else math.inf)
            hi = float(tp) if tp is not None else (math.inf if is_long else -math.inf)
            if not (math.isfinite(lo) or sl is None) or not (math.isfinite(hi) or tp is None):
                return False
            ok = (lo < ref < hi) if is_long else (hi < ref < lo)
            if ok:
                return True

            if self._qw_bracket_skipped < 3:
                side = "long" if is_long else "short"
                self._qw_bracket_examples = list(self._qw_bracket_examples) + [
                    "%s entry %.6g with stop %s and target %s"
                    % (side, ref,
                       "%.6g" % lo if sl is not None else "none",
                       "%.6g" % hi if tp is not None else "none")
                ]
            self._qw_bracket_skipped = int(self._qw_bracket_skipped) + 1
            return False

        def init(self) -> None:  # type: ignore[override]
            super().init()
            self._qw_arm_broker()

        def _qw_arm_broker(self) -> None:
            """Catch the bracket rejection at the BROKER, not at buy()/sell().

            Overriding `buy`/`sell` only covers orders placed through the
            subclass. It does not cover `Strategy.buy(self, ...)` called on the
            base class directly, nor any other route into the order API — and
            those escape completely, taking the whole run with them. Verified:
            with only the buy()/sell() pre-check in place, a strategy calling
            `Strategy.buy(self, ...)` still raised and killed the backtest.

            `_Broker.new_order` is the one choke point every order passes
            through, and it is where backtesting.py raises. Hooking the broker
            INSTANCE (as `_exit_reason_strategy` already does for close
            reasons, so concurrent runs never collide) makes the guarantee
            total: an invalid bracket can no longer end a run by any path.

            This is the backstop for F-R14 — a production run raised
            `ValueError: Long orders require: SL (6809.5) < LIMIT (6810.2999) < TP (6810.25)`
            with the pre-check deployed and demonstrably intercepting that exact
            shape, and the escaping route was never identified. Rather than
            leave a known-fatal exception live on the strength of an argument
            that it cannot happen, the rejection is caught and converted into
            the same outcome as the pre-check: dropped, counted, disclosed.
            Never repriced.

            Only the bracket-ordering ValueError is swallowed. Anything else
            propagates — a strategy broken some other way must still fail loudly.
            """
            broker = getattr(self, "_broker", None)
            if broker is None or getattr(broker, "_qw_bracket_armed", False):
                return
            original = broker.new_order
            strat = self

            def _guarded_new_order(*a: Any, **kw: Any) -> Any:
                try:
                    return original(*a, **kw)
                except ValueError as exc:
                    if "orders require" not in str(exc):
                        raise
                    if strat._qw_bracket_skipped < 3:
                        strat._qw_bracket_examples = list(strat._qw_bracket_examples) + [
                            "broker rejected: %s" % str(exc)[:120]
                        ]
                    strat._qw_bracket_skipped = int(strat._qw_bracket_skipped) + 1
                    log.warning("bracket rejected by broker: %s", exc)
                    return None

            broker.new_order = _guarded_new_order
            broker._qw_bracket_armed = True

        def buy(self, *args: Any, **kwargs: Any) -> Any:
            if not self._qw_check_bracket(True, kwargs):
                return None
            return super().buy(*args, **kwargs)

        def sell(self, *args: Any, **kwargs: Any) -> Any:
            if not self._qw_check_bracket(False, kwargs):
                return None
            return super().sell(*args, **kwargs)

    _BracketGuarded.__name__ = getattr(strategy_cls, "__name__", "Strategy")
    _BracketGuarded.__qualname__ = _BracketGuarded.__name__
    return _BracketGuarded


def _bracket_payload(stats: Any) -> Optional[Dict[str, Any]]:
    """Skipped-bracket telemetry, or None when nothing was skipped."""
    try:
        strat = stats.get("_strategy")
    except Exception:
        return None
    if strat is None:
        return None
    skipped = int(getattr(strat, "_qw_bracket_skipped", 0) or 0)
    if skipped <= 0:
        return None
    return {
        "skipped": skipped,
        "examples": list(getattr(strat, "_qw_bracket_examples", []) or [])[:3],
    }


def _exit_reason_strategy(
    strategy_cls: Any,
    last_bar: int,
    sink: List[str],
    sl_sink: Optional[List[Optional[float]]] = None,
    tp_sink: Optional[List[Optional[float]]] = None,
    removed_sink: Optional[List[Optional[Tuple[int, float]]]] = None,
) -> Any:
    """Wrap a Strategy class so it records how each trade closes, in close order
    (which matches the order of `_broker.closed_trades` and the `_trades` rows).

    backtesting.py 0.3.3 exposes no exit-reason on the `_trades` DataFrame, and
    once a contingent SL/TP order fires the broker clears it — so by close time
    both `Trade.sl`/`.tp` and the order's own trigger price read back as None,
    and a fired side can't be told apart from a side that was never set. We hook
    the broker's `_open_trade` to snapshot each trade's original SL/TP prices,
    then classify at `_close_trade`: the exit `price` equals the triggering
    order's price for an SL/TP fill, so price-proximity to the snapshot is
    authoritative. Both hooks are installed on the broker *instance* (not the
    class), so concurrent runs never collide.

    Values appended to `sink` (matching the TS union in lib/backtester.ts):
      "stop"        — stop-loss hit
      "target"      — take-profit hit
      "end_of_data" — still open at the last bar, force-closed by the engine
      "signal"      — strategy closed it (e.g. position.close())

    When `sl_sink` is provided, the trade's original stop-loss price (snapshotted
    at open) is appended to it in the same close order — None when the strategy
    set no stop. The adapter turns that into `initialRiskPct` / `rMultiple`.

    When `tp_sink` is provided, the trade's original take-profit price
    (snapshotted at open, same as `sl_sink`) is appended to it in the same
    close order — None when the strategy set no target. The adapter uses the
    paired sl/tp snapshots to detect intrabar-ambiguous stop exits.

    When `removed_sink` is provided, it gets `(bar, level)` in the same close
    order for a trade that closed with NO stop in force after having one — the
    bar in whose `next()` the strategy removed it, and the level it removed —
    and None for every other trade. Round r101 P4 (chat_mvitks7z_30d2a9312b):
    `for o in self.orders: o.cancel()` at each new day also cancels an open
    trade's contingent stop-loss (backtesting.py lists it in `self.orders`), and
    the broker fills a session's first bar before `next()` runs, so a position
    carried overnight, or filled at the open, ran on with no stop — 3 of 25
    trades, one for 35 days. The adapter turns this into `stopRemovedBar` /
    `stopCrossedBar`.
    """

    # Original SL/TP prices captured at open, keyed by trade identity. A fired
    # contingent order is degenerate by close time (its trigger is nulled the
    # moment it converts to a market order), so we can't read the price off the
    # order — we read it from the open call instead.
    def _classify(
        sl: Any,
        tp: Any,
        entry: float,
        price: float,
        time_index: int,
        is_long: Optional[bool] = None,
    ) -> str:
        """Why did this trade close?

        Classifying by price PROXIMITY to the bracket — "is the fill within a
        whisker of the stop?" — silently mislabels every GAPPED exit. When a bar
        opens straight through the stop, the broker fills at that open, which can
        sit far beyond the stop, so the proximity test misses and the trade is
        reported as a discretionary "signal" exit.

        Measured on a real ES run: entered 2020-05-01 at 2874.50 with the stop at
        2817.01; 2020-05-04 opened at 2777.25 — 39.76 points BELOW the stop. The
        trade lost more than its stop allowed and the card called it "signal".
        That reads as "my exit rule underperformed" when the truth is "a gap blew
        through my risk limit" — different lessons, and only one of them is about
        the strategy.

        So test at-or-BEYOND the level, in the direction the bracket protects.

        Direction comes from the TRADE (`is_long`), not from where the stop sits
        relative to the entry. Inferring it from the bracket held only while
        stops stayed put: a trailing stop climbs, and once it passes the entry
        price a long's stop sits ABOVE its entry — so the inference read the
        trade as a short and tested the wrong side. Measured: a long entered at
        105.00 with the stop trailed to 123.50 filled at 120.00 and came back
        "signal". `is_long` is None only for callers that cannot say, which keeps
        the old inference as a fallback.
        """
        tol = abs(entry) * 1e-4 if entry else 1e-6
        if tp is not None:
            tp_f = float(tp)
            if not entry:
                if abs(price - tp_f) <= tol:
                    return "target"
            else:
                long_side = is_long if is_long is not None else tp_f > entry
                if (price >= tp_f - tol) if long_side else (price <= tp_f + tol):
                    return "target"
        if sl is not None:
            sl_f = float(sl)
            if not entry:
                if abs(price - sl_f) <= tol:
                    return "stop"
            else:
                long_side = is_long if is_long is not None else sl_f < entry
                if (price <= sl_f + tol) if long_side else (price >= sl_f - tol):
                    return "stop"
        if time_index >= last_bar >= 0:
            return "end_of_data"
        return "signal"

    class _ExitReasonStrategy(strategy_cls):  # type: ignore[valid-type, misc]
        def init(self):
            broker = self._broker
            orig_open = broker._open_trade
            orig_close = broker._close_trade
            brackets: Dict[int, tuple] = {}
            # The bracket IN FORCE AT EXIT, which is a different question from the
            # one `brackets` answers. A trailing stop rewrites `trade.sl` every
            # bar: the INITIAL level is the risk the trade took (initialRiskPct),
            # the LAST level is what the broker actually filled against. Asking
            # `_classify` the first question and expecting the second labelled
            # every trailing-stop exit "signal" — the fill sits nowhere near the
            # opening stop, so the at-or-beyond test misses and falls through.
            #
            # Seen on a promoted /iterate winner: a 2xATR trailing stop closed a
            # long at +1.45%, above its entry, and the trade list called it a
            # discretionary signal exit. That reads as "my exit rule worked" when
            # the truth is "my trailing stop took me out" — and the two lead to
            # opposite changes.
            live: Dict[int, tuple] = {}
            # ROUND 53 (P7, and P1 from the other side). Trades not yet seen by
            # `next()` — their bracket is still the ORDER's, measured against a
            # price the trade had not traded at. See `anchored` below.
            unanchored: set = set()
            # Round r101 P4: a stop in force before a bar's `next()` and gone after
            # it, (bar, level), until a stop is in force again. See `removed_sink`.
            removed: Dict[int, Tuple[int, float]] = {}

            def _open(price, size, sl, tp, time_index):
                orig_open(price, size, sl, tp, time_index)
                # The trade just appended is the one this call opened.
                if broker.trades:
                    brackets[id(broker.trades[-1])] = (sl, tp)
                    live[id(broker.trades[-1])] = (sl, tp)
                    unanchored.add(id(broker.trades[-1]))

            def _close(trade, price, time_index):
                sl, tp = brackets.pop(id(trade), (None, None))
                unanchored.discard(id(trade))
                live_sl, live_tp = live.pop(id(trade), (sl, tp))
                entry = _safe_float(getattr(trade, "entry_price", None))
                size = _safe_float(getattr(trade, "size", None))
                is_long = (size > 0) if size else None
                # Classify against the live bracket; report the opening one.
                sink.append(_classify(live_sl, live_tp, entry, price, time_index, is_long))
                if sl_sink is not None:
                    sl_sink.append(float(sl) if sl is not None else None)
                if tp_sink is not None:
                    tp_sink.append(float(tp) if tp is not None else None)
                gone = removed.pop(id(trade), None)
                if removed_sink is not None:
                    removed_sink.append(gone if live_sl is None else None)
                return orig_close(trade, price, time_index)

            broker._open_trade = _open    # instance-level; shadow the class methods
            broker._close_trade = _close
            self._qw_brackets = brackets
            self._qw_live = live
            self._qw_unanchored = unanchored
            self._qw_removed = removed
            super().init()

        def next(self):
            super().next()
            # A stop attached on a LATER bar than the entry was invisible here:
            # `_open_trade` snapshots (sl, tp) once, and a strategy that sets
            # `trade.sl` afterwards left that snapshot None forever. So a run
            # that genuinely carried a 2% stop reported initialRiskPct=null on
            # every trade, and rMultiple with it.
            #
            # That is not an exotic pattern — it is the correct way to anchor a
            # stop to the real fill price, because the entry fills at the next
            # bar's open and the signal bar's close is not the entry. The API
            # skill now teaches it, so the engine has to report it.
            #
            # Take the FIRST non-None level, never a later one: a trailing stop
            # rewrites `trade.sl` on every bar, and the trade's INITIAL risk is
            # the first protective level in force, not the last.
            brackets = self._qw_brackets
            unanchored = self._qw_unanchored
            for t in self._broker.trades:
                prev = brackets.get(id(t))
                if prev is None:
                    continue
                # ROUND 53 (P7): the FIRST bar this position is open, after the
                # strategy's own `next()` has run, is when the trade's initial
                # risk exists. Until then the only bracket on record is the
                # ORDER's, computed from the signal bar's close — a price the
                # trade never traded at. A strategy that corrects the level to
                # the real fill ("trade.sl = trade.entry_price - stop") is doing
                # the right thing, and the correction was being discarded:
                # every stop exit on P7's run lost exactly its 8.00-point stop
                # while initialRiskPct reported 7.50-8.25, so rMultiple read
                # -0.97 to -1.07 on trades that each lost precisely 1R.
                #
                # Adopt whatever is in force now, ONCE. Later rewrites are a
                # trailing stop and still belong to `live`, not here — the
                # initial risk is the first level in force, not the last.
                if id(t) in unanchored:
                    unanchored.discard(id(t))
                    now_sl = _safe_float(getattr(t, "sl", None)) if getattr(t, "sl", None) is not None else None
                    now_tp = _safe_float(getattr(t, "tp", None)) if getattr(t, "tp", None) is not None else None
                    if now_sl is not None or now_tp is not None:
                        prev = (
                            now_sl if now_sl is not None else prev[0],
                            now_tp if now_tp is not None else prev[1],
                        )
                        brackets[id(t)] = prev
                sl, tp = prev
                if sl is None:
                    live_sl = getattr(t, "sl", None)
                    if live_sl is not None:
                        sl = _safe_float(live_sl)
                if tp is None:
                    live_tp = getattr(t, "tp", None)
                    if live_tp is not None:
                        tp = _safe_float(live_tp)
                if (sl, tp) != prev:
                    brackets[id(t)] = (sl, tp)
                # Track the CURRENT level separately, so a stop that trails is
                # still recognised as a stop when it fills. Unlike `brackets`
                # above, this one follows every rewrite.
                cur_sl = _safe_float(getattr(t, "sl", None)) if getattr(t, "sl", None) is not None else None
                cur_tp = _safe_float(getattr(t, "tp", None)) if getattr(t, "tp", None) is not None else None
                # Round r101 P4: the strategy's own `next()` removed a stop that was
                # in force (a cancel of every order cancels the trade's contingent
                # stop-loss too). The broker has already walked this bar with it.
                before_sl = self._qw_live.get(id(t), (None, None))[0]
                if cur_sl is not None:
                    self._qw_removed.pop(id(t), None)
                elif before_sl is not None:
                    self._qw_removed[id(t)] = (len(self.data) - 1, float(before_sl))
                self._qw_live[id(t)] = (cur_sl, cur_tp)

    return _ExitReasonStrategy


def _trade_from_strategy(strategy_cls: Any, trade_from: int) -> Any:
    """Run the strategy over the warm-up bars, but place no order on them.

    ROUND 83 (P8). A tested window used to be the only bars the engine saw, so a
    200-day average had no value for the window's first 200 sessions: the SPY
    2007-2009 card traded 6 times at a 100% win rate where the same code, with
    earlier history, trades 13 times, and the 2020 card lost the COVID-crash
    trade. The app now sends `tradeFromIndex` bars from BEFORE the window. The
    strategy runs over all of them — `init()` computes every indicator on the
    whole series and `next()` builds its own state — but an order is placed
    only from the window's first bar on. An order placed on bar i fills on bar
    i+1 or later, so nothing fills and no cost is charged before the window, and
    the account enters it flat, at its starting cash.

    Both doors are closed, as `_bracket_guard_strategy` closes them: `buy()` and
    `sell()` on this class, which wraps every other so a warm-up signal never
    reaches the sizing, cost or bracket wrappers and their counters; and the
    broker's `new_order`, for a strategy that calls `Strategy.buy(self, ...)` on
    the base class. A blocked order returns None, like a skipped bracket.
    """
    if trade_from <= 0:
        return strategy_cls

    class _TradeFrom(strategy_cls):  # type: ignore[valid-type, misc]
        # Read off the INSTANCE after the run, like the bracket counters.
        _qw_warmup_blocked = 0

        def _qw_in_warmup(self) -> bool:
            return len(self.data) - 1 < trade_from

        def _qw_block(self) -> bool:
            if not self._qw_in_warmup():
                return False
            self._qw_warmup_blocked = int(self._qw_warmup_blocked) + 1
            return True

        def init(self) -> None:  # type: ignore[override]
            super().init()
            broker = getattr(self, "_broker", None)
            if broker is None or getattr(broker, "_qw_trade_from_armed", False):
                return
            original = broker.new_order
            strat = self

            def _gated_new_order(*a: Any, **kw: Any) -> Any:
                if strat._qw_block():
                    return None
                return original(*a, **kw)

            broker.new_order = _gated_new_order
            broker._qw_trade_from_armed = True

        def buy(self, *args: Any, **kwargs: Any) -> Any:
            if self._qw_block():
                return None
            return super().buy(*args, **kwargs)

        def sell(self, *args: Any, **kwargs: Any) -> Any:
            if self._qw_block():
                return None
            return super().sell(*args, **kwargs)

    _TradeFrom.__name__ = getattr(strategy_cls, "__name__", "Strategy")
    _TradeFrom.__qualname__ = _TradeFrom.__name__
    return _TradeFrom


def _early_close_flat_bars(index: Any, sessions: List[str]) -> Dict[int, str]:
    """Bar position -> New York date: the bar BEFORE the last bar of each listed session.

    An order placed on a bar fills at the next bar's open, so a close placed on
    this bar fills at the open of the session's last bar — where a strategy's
    own "signal at 15:50, filled at 15:55" flatten lands on a full session.
    """
    if not sessions or not isinstance(index, pd.DatetimeIndex) or len(index) == 0:
        return {}
    idx = index if index.tz is not None else index.tz_localize("UTC")
    days = np.asarray(idx.tz_convert("America/New_York").strftime("%Y-%m-%d"))
    out: Dict[int, str] = {}
    for day in set(sessions):
        at = np.flatnonzero(days == day)
        if len(at) >= 2:
            out[int(at[-2])] = day
    return out


def _session_end_flat_bars(index: Any) -> Dict[int, str]:
    """Bar position -> New York date: the bar BEFORE the last bar of every session in the data.

    ROUND 85 (P18). "09:30 to 16:00 New York only" became a flatten on the bar
    whose clock reads 15:55 or later — the session's LAST bar, since a bar is
    labelled by its open and regular-session data has no 16:00 bar — so the close
    it placed filled at the next session's 09:30 open: 32 of the first 200 trades
    exited on a later New York date. Closing on the bar before lands the exit at
    the open of the last bar, as on an early close (`_early_close_flat_bars`).
    The data's final date is left out: its last bar is where the data ends, not
    where that session did.
    """
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return {}
    idx = index if index.tz is not None else index.tz_localize("UTC")
    days = np.asarray(idx.tz_convert("America/New_York").strftime("%Y-%m-%d"))
    out: Dict[int, str] = {}
    for last in np.flatnonzero(days[:-1] != days[1:]):
        if last >= 1 and days[last - 1] == days[last]:
            out[int(last - 1)] = str(days[last])
    return out


def _early_close_flat_strategy(strategy_cls: Any, flat_at: Dict[int, str]) -> Any:
    """Be flat by an early close when the trader's rule is to be flat by the session's end.

    ROUND 84 (P1, P5). A generated "flat by the end of the session" keys its
    flatten to a clock minute — `minute == 950`, a 15:50-16:00 window — and on a
    13:00 early close that minute never comes: P1's QQQ long opened 2024-07-03
    was carried to 2024-07-05, and the one carry put the whole run on the
    overnight leverage cap. The app sends the early-close sessions in the data
    only when the RECORD says the strategy is flat by a time or by the session's
    end (lib/earlyCloseFlat.ts). On each, after the strategy's own `next()` on
    the bar before the session's last, a position still open is closed at the
    last bar's open, and a pending entry order is cancelled so none fills into
    the close; a bracket's own stop and target go with the position, and a close
    the strategy placed itself on that bar is left to fill, not doubled. What was
    closed is reported by session, for the card to say. ROUND 85: the same close
    on every session's last bar when `flatAtSessionEnd` is sent.
    """
    if not flat_at:
        return strategy_cls

    class _EarlyCloseFlat(strategy_cls):  # type: ignore[valid-type, misc]
        def init(self) -> None:  # type: ignore[override]
            super().init()
            self._qw_early_close_closed: List[str] = []

        def next(self) -> None:  # type: ignore[override]
            super().next()
            day = flat_at.get(len(self.data) - 1)
            if day is None:
                return
            # An entry still pending is cancelled; a close the strategy placed
            # itself on this bar stands, and is not doubled.
            # backtesting.py calls a `trade.close()` order "contingent" too, like
            # the bracket's stop and target, so the close is told from those by
            # identity (round 85: `is_contingent` let every own close be doubled).
            closing = set()
            for order in list(self.orders):
                parent = order.parent_trade
                if parent is None:
                    order.cancel()
                elif order is not parent._sl_order and order is not parent._tp_order:
                    closing.add(id(parent))
            # Reported only when the engine closed something itself: on a full
            # session a strategy that flattens on its own signal leaves nothing.
            open_trades = [trade for trade in self.trades if id(trade) not in closing]
            for trade in open_trades:
                trade.close()
            if open_trades:
                self._qw_early_close_closed.append(day)

    _EarlyCloseFlat.__name__ = getattr(strategy_cls, "__name__", "Strategy")
    _EarlyCloseFlat.__qualname__ = _EarlyCloseFlat.__name__
    return _EarlyCloseFlat


def _window_stats(stats: Any, df: pd.DataFrame, trade_from: int) -> Tuple[Any, pd.DataFrame]:
    """The run's statistics over the tested window alone: bars `trade_from` on.

    `_trade_from_strategy` guarantees no trade before the window and an account
    at its starting cash on the window's first bar, so the window's slice of the
    equity curve IS the window's run. backtesting.py's own `compute_stats` is
    called on that slice, the window's bars and the trades re-indexed to it, so
    return, drawdown, exposure, buy-and-hold and every trade's bar index read as
    if the window were the whole series — which is what the card says it tested.
    """
    from backtesting._stats import compute_stats

    trades = stats.get("_trades")
    trades = trades.copy() if isinstance(trades, pd.DataFrame) else pd.DataFrame()
    if not trades.empty:
        trades["EntryBar"] = trades["EntryBar"] - trade_from
        trades["ExitBar"] = trades["ExitBar"] - trade_from
    equity = stats["_equity_curve"]["Equity"].to_numpy()[trade_from:]
    window = df.iloc[trade_from:]
    windowed = compute_stats(
        trades=trades, equity=equity, ohlc_data=window,
        strategy_instance=stats.get("_strategy"), risk_free_rate=0.0,
    )
    return windowed, window


def _indicator_start_bar(stats: Any) -> Optional[int]:
    """The bar backtesting.py first calls `next()` on: one past the last
    indicator's first value, exactly as `Backtest.run` computes its `start`.
    Before it, no signal can fire, whatever the strategy's rules."""
    strat = stats.get("_strategy") if hasattr(stats, "get") else None
    if strat is None:
        return None
    try:
        from backtesting.backtesting import _Indicator

        firsts = [
            int(np.isnan(v.astype(float)).argmin(axis=-1).max())
            for v in vars(strat).values()
            if isinstance(v, _Indicator)
        ]
    except Exception:
        return None
    return 1 + max(firsts, default=0)


def _downsample_curve(
    arr: List[Any],
    cap: int = MAX_CURVE_POINTS,
    dates: Optional[List[str]] = None,
    drawdown: Optional[List[float]] = None,
) -> List[Any]:
    """Stride-sample `arr` down to ~`cap` points, always keeping the last point.
    Parallel curves downsampled with the same cap, the same `dates` and the
    same `drawdown` share one index set, so they stay index-aligned.

    ROUND 79 (P1): with `dates` (the FULL-resolution bar dates, parallel to
    `arr`), the last bar of every calendar month is kept too. The monthly
    heatmap (lib/monthlyReturns.ts) closes each month on the last point it
    sees in that month; on a stride-20 curve that was up to 19 bars before the
    month's end, so the last session's P&L was booked to the NEXT month — SPY
    October 2021 read −0.21% while its 11 trades netted +$16.17 and the
    product of the months still equalled the net return. The month is the
    string's 'YYYY-MM' prefix, the same rule the heatmap uses. Adds at most
    one point per month.

    2026-09-29: with `drawdown` (the FULL-resolution drawdown curve, parallel
    to `arr`), the bar of the maximum drawdown and the equity peak it is
    measured from are kept too. SPY daily 1993-2026 (8,473 bars, stride 2):
    the card's max drawdown was 30.9% and the deepest point the returned curve
    still held was 29.1% — the trough fell on a dropped bar, and the chart
    below the card drew a shallower worst case than the card reported. Adds at
    most two points."""
    if len(arr) <= cap:
        return arr
    stride = math.ceil(len(arr) / cap)
    keep = set(range(0, len(arr), stride))
    # ROUND 68 (P6): decided by INDEX, not by value. Comparing values dropped
    # the last point of a curve that ended flat (equal last two equities) while
    # keeping it for `dates` (all distinct), so the parallel curves came back
    # 4,000 and 4,001 long — the chart ended a bar early, the benchmark was
    # measured to the wrong bar, and a drawdown array one short read as 0 at
    # the end.
    keep.add(len(arr) - 1)
    if dates is not None and len(dates) == len(arr):
        for i in range(len(dates) - 1):
            if str(dates[i])[:7] != str(dates[i + 1])[:7]:
                keep.add(i)
    if drawdown is not None and len(drawdown) == len(arr):
        # The first bar at the maximum, and the last bar at or before it where
        # the drawdown is 0 — equity at its running high, which is the peak the
        # maximum is measured from (the curve is built so that bar reads 0.0).
        trough = max(range(len(drawdown)), key=lambda i: drawdown[i])
        peak = trough
        while peak > 0 and drawdown[peak] > 0:
            peak -= 1
        keep.add(trough)
        keep.add(peak)
    return [arr[i] for i in sorted(keep)]



def _leverage_block(
    stats: Any, cash: Optional[float], multiplier: float
) -> Optional[Dict[str, Any]]:
    """Summarize the exposure the run actually took on.

    Read off the strategy INSTANCE, not the class: `self._qw_lev_max = ...`
    binds an instance attribute, which is the second reason the pre-existing
    `_qw_min_unit_fills` / `_qw_suppressed_orders` counters were useless — even
    a reader would have seen the class default of 0.

    Realized fields (`maxAtEntry`, `maxContracts`, `fills`, …) are measured at
    FILL, off the broker hook; `requested*` fields are measured at ORDER
    SUBMISSION, in the sizing wrapper. Until 2026-08-31 the realized names
    carried submission-time numbers, so a run whose every order was
    margin-rejected reported "313x held" over zero trades (V-10/V-23).

    None for a cash instrument (multiplier 1) that filled normally — notional
    is equity and there is nothing to disclose. A cash run whose orders were
    too small to fund one whole unit, or that submitted orders and filled
    nothing, DOES get a block: that absence was exactly how "0.1 BTC" became a
    blank zero-trade card with no reason (V-24).
    """
    if not multiplier:
        return None
    strat = None
    try:
        strat = stats.get("_strategy")
    except Exception:
        strat = None
    if strat is None:
        return None
    n = int(getattr(strat, "_qw_lev_n", 0) or 0)
    req_n = int(getattr(strat, "_qw_req_n", 0) or 0)
    suppressed = int(getattr(strat, "_qw_suppressed_orders", 0) or 0)
    sub_unit = int(getattr(strat, "_qw_sub_unit_requests", 0) or 0)
    if multiplier == 1.0:
        if not (sub_unit or suppressed or (req_n and n <= 0)):
            return None
    elif not (n or req_n or suppressed):
        return None
    lev_sum = _safe_float(getattr(strat, "_qw_lev_sum", 0.0))
    return {
        "multiplier": multiplier,
        "startingCash": _safe_float(cash) if cash is not None else None,
        "maxAtEntry": _safe_float(getattr(strat, "_qw_lev_max", 0.0)),
        "meanAtEntry": (lev_sum / n) if n > 0 else 0.0,
        "maxContracts": _unit_count(getattr(strat, "_qw_contracts_max", 0) or 0),
        "maxNotional": _safe_float(getattr(strat, "_qw_notional_max", 0.0)),
        # The max-leverage fill, measured on ONE bar, so a sentence quoting all
        # three reconciles: notionalAtMaxLeverage / equityAtMaxLeverage ==
        # maxAtEntry. `maxNotional` above is the largest position ever held,
        # which is a different fill, and `startingCash` is a third one — see
        # `_ContractSized._qw_lev_max_notional` for what that cost the card.
        "contractsAtMaxLeverage": _unit_count(getattr(strat, "_qw_lev_max_contracts", 0) or 0),
        "notionalAtMaxLeverage": _safe_float(getattr(strat, "_qw_lev_max_notional", 0.0)),
        "equityAtMaxLeverage": _safe_float(getattr(strat, "_qw_lev_max_equity", 0.0)),
        "fills": n,
        # Fills that took ONE contract because the account could not afford a
        # whole one at the requested fraction — the branch whose comment
        # claimed it "is disclosed as leverage".
        "minUnitFills": int(getattr(strat, "_qw_min_unit_fills", 0) or 0),
        # Orders declined outright because a genuinely small fraction could not
        # buy a single contract. A zero-trade run can finally say WHY.
        "suppressedOrders": suppressed,
        # ── Requested-side ledger, measured at ORDER SUBMISSION ──────────────
        # One coherent snapshot at the max-requested-leverage submission, so
        # notionalAtMaxRequested / equityAtMaxRequested == requestedMaxLeverage
        # exactly — the same reconciliation contract the realized snapshot
        # keeps (see test_leverage_sentence_reconciles).
        "ordersRequested": req_n,
        # Market submissions among them: a market order has exactly one way
        # not to fill (margin), so `fills == 0 && marketOrdersRequested > 0`
        # licenses the card to name the margin model as the reason.
        "marketOrdersRequested": int(getattr(strat, "_qw_req_market_n", 0) or 0),
        "requestedMaxLeverage": _safe_float(getattr(strat, "_qw_req_max_lev", 0.0)),
        "contractsAtMaxRequested": _unit_count(getattr(strat, "_qw_req_max_contracts", 0) or 0),
        "notionalAtMaxRequested": _safe_float(getattr(strat, "_qw_req_max_notional", 0.0)),
        "equityAtMaxRequested": _safe_float(getattr(strat, "_qw_req_max_equity", 0.0)),
        # Cash-instrument orders whose fraction funds less than one whole
        # unit — dropped silently by the native engine, counted here so the
        # card can say why. A share is the unit on a stock; a fractional run
        # (crypto) counts 1/COIN_UNITS of a coin, so this is ~never non-zero.
        "subUnitRequests": sub_unit,
        "subUnitMaxFraction": _safe_float(getattr(strat, "_qw_sub_unit_max_frac", 0.0)),
        "subUnitUnitPrice": _safe_float(getattr(strat, "_qw_sub_unit_unit_price", 0.0)),
    }


def _order_fills_block(stats: Any, multiplier: float, margin: float = 1.0) -> Optional[Dict[str, Any]]:
    """What the broker did with the entry orders, for EVERY instrument.

    Round 83 (P1): `_leverage_block` returns None for a cash run that filled
    anything, so a QQQ run that filled 14 of its entries and had the rest
    cancelled for want of cash said nothing — and asked, the product said it
    could not tell whether an order was submitted and not filled. This block is
    always present when the strategy ran through the sizing wrapper; zeros are
    a statement ("every entry order filled"), not an absence.

    `entryOrders` counts entry orders the broker DECIDED (filled or cancelled);
    `requested` counts submissions, which also includes orders the strategy or
    a later order cancelled before a decision and any left pending at the end.
    """
    strat = None
    try:
        strat = stats.get("_strategy")
    except Exception:
        strat = None
    if strat is None or not hasattr(strat, "_qw_entry_orders"):
        return None
    decided = int(getattr(strat, "_qw_entry_orders", 0) or 0)
    submitted = int(getattr(strat, "_qw_submitted", 0) or 0)
    try:
        waiting = sum(1 for o in strat._broker.orders if not o.parent_trade)
    except Exception:
        waiting = 0
    return {
        "requested": int(getattr(strat, "_qw_req_n", 0) or 0),
        # Entry orders the broker accepted into its queue.
        "submitted": submitted,
        # Decided WITHIN the data: the engine's pass after the last bar holds
        # entries back (round 84, P7; M-01), so none is decided there.
        "entryOrders": decided,
        "filled": int(getattr(strat, "_qw_opens", 0) or 0),
        # Never decided: cancelled by the strategy's own code, or replaced by a
        # newer order (exclusive orders) — a limit that expired unfilled.
        "cancelledUnfilled": max(0, submitted - decided - waiting),
        # Still waiting when the data ended, including an entry queued on the
        # last bar.
        "pendingAtEnd": waiting,
        # Round 88 (P3): a stop or limit entry on each side placed on one bar
        # (`_oco_entry_strategy`): pairs placed, siblings cancelled when the
        # other side filled, and of those fills, ones where the bar reached both
        # levels and could not show which came first.
        "ocoPairs": int(getattr(strat, "_qw_oco_pairs", 0) or 0),
        "ocoCancelled": len(getattr(strat, "_qw_oco_cancelled", ()) or ()),
        "ocoBothReached": int(getattr(strat, "_qw_oco_both_reached", 0) or 0),
        # Worth more than the cash (futures: the initial margin) the account
        # had available when the broker came to fill it.
        "cancelledForCash": int(getattr(strat, "_qw_cash_rejected", 0) or 0),
        # A fraction of equity that bought less than one whole unit.
        "cancelledSubUnit": int(getattr(strat, "_qw_subunit_rejected", 0) or 0),
        # The first few bars a cash cancellation happened on — dates, no prices.
        "cancelledExamples": list(getattr(strat, "_qw_cash_rejected_dates", None) or []),
        # Futures above multiplier 1 run on initial margin; a cash instrument
        # runs on cash, 1:1, unless the trader stated a leverage (then on its
        # margin). `leverage` is the engine's own 1 / margin for this run.
        "marginLent": bool(margin < 1.0),
        "leverage": (1.0 / margin) if margin > 0 else 1.0,
        # A Pine script's settings, acknowledged only when asked for (2026-09-30).
        **({"pyramiding": int(strat._QW_PYRAMIDING)} if int(getattr(strat, "_QW_PYRAMIDING", 1) or 1) > 1 else {}),
        **({"fractionsOfEquity": True} if getattr(strat, "_QW_FRACTIONS_OF_EQUITY", False) else {}),
        # Round 98 (Defect 1): entry orders that closed an open trade in their
        # own direction (exclusive orders; 0 above one entry per direction),
        # and, above one, the bars with a waiting entry on each side.
        "sameSideReplaced": int(getattr(strat, "_qw_same_side_replaced", 0) or 0),
        **(
            {"twoSidedPending": len(getattr(strat, "_qw_two_sided_bars", None) or ())}
            if int(getattr(strat, "_QW_PYRAMIDING", 1) or 1) > 1 else {}
        ),
    }


# ─── Per-trade account-return conservation ─────────────────────────────────────
#
# `accountReturnPct` is only meaningful because of one identity: chaining every
# trade's account return reproduces the account's OWN growth over the traded
# span. It holds because the account is FLAT between one exit and the next
# entry, so the ratios telescope.
#
# That identity was never asserted anywhere, and for the entire life of the
# product the baseline was the entry bar's own close — which already contains
# the trade's first-bar P&L. A trade that made $139.60 was recorded as 0.0, and
# a Monte Carlo built on that series advertised "97% profitable paths" beside a
# card reading -8.8% net / 48.7% max drawdown. No test caught it because the
# identity that would have caught it was never checked at runtime.
#
# The check below is COMBINATORIAL FIRST, and that ordering is the whole design.
# It establishes ON THE INDICES that the telescoping premise actually holds — no
# overlapping positions, account flat across every gap — and only then compares
# the chained product to the curve. Comparing the product unconditionally
# false-positives, because the premise genuinely fails whenever two positions
# are open at once; there the right answer is to WITHHOLD the series, not to
# flag the arithmetic. Fractional sizing (`self.buy(size=0.1)`) is NOT such a
# case: it changes each trade's magnitude but leaves the account flat between
# trades, so it telescopes exactly and must not fire.

# Flatness epsilon. Between trades the account is genuinely untouched, so in a
# correct run these readings are bit-identical and any real epsilon is generous.
_ACCT_EPS = 1e-9


def _eq_same(a: float, b: float, eps: float = _ACCT_EPS) -> bool:
    """Are two normalized equity readings the same number, to within `eps`?"""
    return abs(a - b) <= eps * max(1.0, abs(a), abs(b))


def _account_conservation_failure(
    trades_out: List[Dict[str, Any]],
    equity_curve: List[float],
    initial_equity: Optional[float],
) -> Optional[str]:
    """Why the per-trade account series must NOT ship — or None if it may.

    `equity_curve` is the FULL-resolution curve, normalized by the close of
    bar 0, with indices that still line up with entryIndex/exitIndex (the curve
    shipped to the client is downsampled later and no longer does).

    `initial_equity` is the account BEFORE bar 0 in those same normalized units.
    It equals 1.0 in every run whose first fill lands on bar 1 or later —
    backtesting.py back-fills the curve's head with the opening cash — and is
    NOT 1.0 when a trade opened on bar 0 itself, which is precisely the case
    where clamping the baseline to `equity_curve[0]` measures the entry bar's
    own P&L as if it preceded the trade. None when the caller did not supply the
    engine's starting cash; harmless unless such a bar-0 trade exists.
    """
    n = len(equity_curve)
    if n == 0 or not trades_out:
        return None

    legs: List[Tuple[int, int]] = []
    for t in trades_out:
        ei = t.get("entryIndex")
        xi = t.get("exitIndex")
        if not isinstance(ei, int) or not isinstance(xi, int):
            return (
                "A trade was reported without usable entry/exit bar indices, so its "
                "account return cannot be measured against the equity curve."
            )
        if ei < 0 or xi < 0 or ei >= n or xi >= n or xi < ei:
            return (
                f"A trade reports bars {ei}→{xi}, which do not lie inside the "
                f"{n}-bar equity curve in that order."
            )
        legs.append((ei, xi))
    legs.sort()

    # (1)/(5) Overlap. Two positions open on the same bar means the account's
    # movement on that bar belongs to both, and a bar-CLOSE curve cannot split
    # it. The telescoping premise is simply false here, so this is carved out
    # rather than fought: withhold, and say why. Covers concurrent positions,
    # pyramiding, and same-bar reversals (exit and re-entry filling at the same
    # bar's open), which is the common always-in-market case.
    overlapping = sum(1 for k in range(1, len(legs)) if legs[k][0] - 1 < legs[k - 1][1])
    if overlapping:
        return (
            f"{overlapping} of {len(legs)} trades opened before the previous one had "
            "closed — concurrent positions, pyramiding, or a same-bar reversal. A "
            "bar-close equity curve cannot say which of two open positions moved the "
            "account, so no per-trade account return is reported for this run."
        )

    # The account the chain starts from.
    if legs[0][0] == 0:
        # (3) The bar-0 entry. There is no bar before bar 0, so the only correct
        # baseline is the starting cash — `equity_curve[0]` is that trade's own
        # entry bar and already contains its first-bar P&L. `initial_equity` is
        # the only source for it; without one, withhold rather than guess.
        if initial_equity is None:
            return (
                "A trade opened on the first bar and the run's starting cash was not "
                "supplied, so there is no pre-entry mark to measure it from."
            )
        base = float(initial_equity)
    else:
        # (2, head) Nothing is held before the first entry, so the account must
        # not have moved between the start of the run and the bar before it.
        # Compared against the curve itself, not against the reported cash — a
        # cash figure that disagreed with the curve would null every run.
        base = equity_curve[0]
        if not _eq_same(equity_curve[legs[0][0] - 1], base):
            return (
                f"The account moved from {base:.6f} to {equity_curve[legs[0][0] - 1]:.6f} "
                f"before the first trade opened at bar {legs[0][0]}, with nothing held."
            )
    if not math.isfinite(base) or base <= 0:
        return "The account's starting value is zero or undefined, so no return ratio exists."

    # (2, gaps) Same requirement between every consecutive pair.
    for k in range(1, len(legs)):
        prev_exit = legs[k - 1][1]
        pre_entry = legs[k][0] - 1
        if pre_entry > prev_exit and not _eq_same(equity_curve[pre_entry], equity_curve[prev_exit]):
            return (
                f"The account moved from {equity_curve[prev_exit]:.6f} to "
                f"{equity_curve[pre_entry]:.6f} between the exit at bar {prev_exit} and "
                f"the entry at bar {legs[k][0]}, with nothing held."
            )

    # Downstream is all-or-nothing (lib/propFirmReplay.ts `hasAccountScale`,
    # lib/monteCarlo.ts `netReturnsWithCost`): one missing value silently drops
    # the whole run to price returns. Withhold explicitly and say so instead.
    chained = 1.0
    for t in trades_out:
        a = t.get("accountReturnPct")
        if not isinstance(a, (int, float)) or not math.isfinite(a):
            return (
                "At least one trade has no measurable account return (the account "
                "reached zero or an undefined value), and a partly-populated series "
                "would compound two different scales into one equity path."
            )
        chained *= 1.0 + float(a)

    # (4) Open-at-end: backtesting.py can leave a position opened on the final
    # bar out of `_trades`, so the curve may keep moving after the last recorded
    # exit. That residual leg is not part of the chain and is NOT asserted — the
    # identity is anchored on the last exit, not on the curve's endpoint.
    expected = equity_curve[legs[-1][1]] / base
    # Float headroom for the product: ~8·n·2⁻⁵² of accumulated rounding, which
    # stays under 1e-9 up to ~560k trades.
    eps = max(_ACCT_EPS, 8 * len(legs) * sys.float_info.epsilon)
    if abs(chained - expected) > eps * max(1.0, abs(chained), abs(expected)):
        return (
            f"Chaining the {len(legs)} per-trade account returns gives {chained:.6f}x, "
            f"but the account's own equity curve reads {expected:.6f}x at the last exit "
            f"(bar {legs[-1][1]}). The account is flat between trades, so those must be "
            "the same number — the per-trade series is describing a different account "
            "than every headline metric, and is withheld."
        )
    return None


def _finite_or_none(v: Any) -> Optional[float]:
    """A backtesting.py stat as a float, or None when it is NaN or absent."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _timedelta_days(v: Any) -> Optional[float]:
    """A backtesting.py duration (pd.Timedelta on a dated index) in days; None for NaT/NaN."""
    if isinstance(v, pd.Timedelta) and not pd.isna(v):
        return v.total_seconds() / 86400.0
    return None


def _adapt_stats_to_backtest_result(
    stats: pd.Series,
    trades_df: pd.DataFrame,
    df: pd.DataFrame,
    commission: float = 0.0,
    exit_types: Optional[List[str]] = None,
    entry_sls: Optional[List[Optional[float]]] = None,
    entry_tps: Optional[List[Optional[float]]] = None,
    cash: Optional[float] = None,
    multiplier: float = 1.0,
    engine_cash: Optional[float] = None,
    entry_cost: float = 0.0,
    exit_cost: float = 0.0,
    fractional: bool = False,
    spread_per_fill: float = 0.0,
    margin: float = 1.0,
    dividends: Optional[Dict[int, float]] = None,
    per_fill_usd: float = 0.0,
    stop_removals: Optional[List[Optional[Tuple[int, float]]]] = None,
    borrow_fracs: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """
    Map backtesting.py stats → our BacktestResult shape
    (`lib/backtester.ts:47-85`). Keys match the TypeScript `metrics` block so
    the /backtest UI renders with zero changes.
    """
    # Build the trades array in our shape.
    #
    # Wave 16.1 (Monte Carlo) enrichment — every row carries the gross,
    # price-based return (`grossReturnPct`), the cost fraction it paid
    # (`commissionPaid`) and the net (`returnPct` = gross − cost), so the MC
    # engine can perturb costs without re-running.
    # `commission` is the fraction the ENGINE folded into the entry fill (0.0 on
    # the /run path since round 34 — see `_cost_charged_strategy`); `entry_cost`
    # and `exit_cost` are the fractions the wrapper debited from cash at each
    # fill. Both paths are honoured so a caller that still runs the engine with
    # a commission gets the de-adjustment it needs.
    c = max(0.0, float(commission))
    entry_cost = max(0.0, float(entry_cost))
    exit_cost = max(0.0, float(exit_cost))
    exit_types = exit_types or []
    entry_sls = entry_sls or []
    entry_tps = entry_tps or []
    stop_removals = stop_removals or []
    n_bars = len(df)
    lows = df["Low"].to_numpy() if n_bars else np.empty(0)
    highs = df["High"].to_numpy() if n_bars else np.empty(0)
    # Engine units are `contracts x multiplier x K` (see `_contract_sized_strategy`
    # and `_cash_scale_for`), so `Size` off the trades frame is NOT a contract
    # count. Dividing by this recovers the count the strategy actually took.
    #
    # It was already being read one line below for its SIGN alone. Nothing
    # published the magnitude, so no consumer could tell a 1-contract trade from
    # a 27-contract one — which is how the prop-firm simulation came to assume a
    # size the run never traded (lib/chatOrchestrator.ts `futuresSizing`).
    unit_scale = _unit_scales(float(multiplier or 0.0), fractional)[0]
    # What `_fill_bar_exit_strategy` decided about each trade's fill bar, read
    # off the closed Trade objects — the list `_trades` is built from, in the
    # same order. Absent (plain Backtest callers) reads as "nothing decided".
    try:
        closed_trades = tuple(getattr(stats.get("_strategy"), "closed_trades", ()) or ())
    except Exception:
        closed_trades = ()
    trades_out: List[Dict[str, Any]] = []
    # Of the unresolved bars counted below, the entry bars of trades whose fill
    # bar the engine could not order (see `_fill_bar_resolution`) — a different
    # cause from a bracket attached after the fill, and named apart in the note.
    unresolved_fill_bar_total = 0
    for row_i, (_, tr) in enumerate(trades_df.iterrows()):
        entry_idx = int(tr.get("EntryBar", 0))
        exit_idx = int(tr.get("ExitBar", entry_idx))
        entry_price = _safe_float(tr.get("EntryPrice"))
        exit_price = _safe_float(tr.get("ExitPrice"))
        size = _safe_float(tr.get("Size"))
        direction = "long" if size >= 0 else "short"
        ret = _safe_float(tr.get("ReturnPct"))
        sign = 1.0 if size >= 0 else -1.0
        # De-adjust the commission-laden fill back to the raw market price.
        #
        # ONLY the entry. backtesting.py 0.3.3 adjusts the entry fill and closes
        # at the UNADJUSTED price ("the adjustment was already made when
        # buying"), so de-adjusting the exit too invented a second charge that
        # was never made. Measured on a flat market at 10bp, where a round trip
        # has no price move and its whole P&L is cost:
        #
        #     gross_return_pct   reported +0.001001   true  0.000000
        #     commission_paid    reported  0.002000   true  0.001000
        #
        # Both wrong, by exactly one commission each, in opposite directions —
        # so `gross - commissionPaid` still came out right and the net path
        # (lib/monteCarlo.ts cost perturbation) never noticed. The published
        # fields were wrong on their own, and any new consumer inherited a 2x
        # cost figure.
        raw_entry = entry_price / (1.0 + sign * c) if (1.0 + sign * c) != 0 else entry_price
        raw_exit = exit_price
        gross_return_pct = (
            sign * (raw_exit / raw_entry - 1.0) if raw_entry not in (0.0, None) else 0.0
        )
        # Cost this trade paid, as a fraction of its entry notional: whatever
        # the engine folded into the fill (gross - engine net), plus what the
        # cash-charged wrapper debited — `entry_cost` on the entry notional and
        # `exit_cost` on the exit notional, the latter rescaled to the entry.
        cash_cost = entry_cost + exit_cost * (raw_exit / raw_entry if raw_entry else 1.0)
        # A price-denominated cost (a pip spread) on both fills, as a fraction
        # of the entry notional: units x offset, twice, over units x entry.
        if spread_per_fill and raw_entry:
            cash_cost += 2.0 * spread_per_fill / raw_entry
        # A flat fee in dollars on both fills (round 98, P1), as a fraction of the entry notional: the fee in engine cash
        # (dollars x the cash scale) twice, over units x entry.
        if per_fill_usd and raw_entry and size:
            cash_cost += 2.0 * per_fill_usd * _unit_scales(float(multiplier or 0.0), fractional)[1] / (abs(size) * raw_entry)
        commission_paid = (gross_return_pct - ret) + cash_cost
        # `returnPct` is NET of every cost, whichever way it was charged.
        ret = ret - cash_cost
        # D181 P11: the borrow this close paid (a short's; 0 on a long), as a fraction of its entry notional — what
        # `_borrow_charged_strategy` debited the account for it. Inside `returnPct`; apart from `commissionPaid`, which
        # the cost perturbations scale. Only on a run that asked for borrow.
        borrow_pct: Optional[float] = None
        if borrow_fracs is not None:
            borrow_pct = float(borrow_fracs[row_i][0]) if row_i < len(borrow_fracs) else 0.0
            ret = ret - borrow_pct
        # And, on a run that carried the vendor's dividends (indices of this
        # frame), it includes the dividends the trade was paid while held, as a
        # fraction of its entry notional: what `_dividend_credited_strategy`
        # credited the account for it, so the account and the trade list stay
        # one total return. `grossReturnPct` stays the price move.
        dividend_pct: Optional[float] = None
        if dividends is not None:
            per_unit = _held_dividend(dividends, entry_idx, exit_idx)
            dividend_pct = sign * per_unit / raw_entry if raw_entry else 0.0
            ret = ret + dividend_pct

        # MAE / MFE — worst / best intrabar excursion over the trade's holding
        # window [entry_idx, exit_idx], as a fraction of entry price. Long: the
        # adverse extreme is the lowest low, favorable is the highest high; short
        # is symmetric. Both are signed so mae ≤ 0 and mfe ≥ 0.
        mae_pct = 0.0
        mfe_pct = 0.0
        if n_bars and entry_price:
            lo = max(0, min(entry_idx, n_bars - 1))
            hi = max(0, min(exit_idx, n_bars - 1))
            if hi >= lo:
                win_low = float(lows[lo:hi + 1].min())
                win_high = float(highs[lo:hi + 1].max())
                if direction == "long":
                    mae_pct = (win_low - entry_price) / entry_price
                    mfe_pct = (win_high - entry_price) / entry_price
                else:
                    mae_pct = (entry_price - win_high) / entry_price
                    mfe_pct = (entry_price - win_low) / entry_price

        # initialRiskPct / rMultiple — from the SL snapshot captured at open by
        # _exit_reason_strategy. Null when the strategy set no stop-loss.
        sl_price = entry_sls[row_i] if row_i < len(entry_sls) else None
        initial_risk_pct: Optional[float] = None
        r_multiple: Optional[float] = None
        # Both PRICE-based: the risk is measured from the raw fill to the stop,
        # and the multiple is the gross (pre-cost) return over it, so a stop
        # that held reads exactly -1.0R and a cost never masquerades as an
        # overrun. Net-of-cost is what `returnPct` is for.
        if sl_price is not None and raw_entry:
            initial_risk_pct = abs(raw_entry - float(sl_price)) / raw_entry
            if initial_risk_pct:
                r_multiple = gross_return_pct / initial_risk_pct

        # Intrabar ambiguity — a recorded "stop" exit is a path-guess if the
        # take-profit would ALSO have filled on the exit bar: an OHLC bar can't
        # say which was touched first, and backtesting.py resolves this
        # pessimistically (the SL order is queued ahead of the TP order — see
        # `_open_trade`). See intrabar-contract.md.
        #
        # Counting only the EXIT bar is exhaustive under exactly one
        # precondition: the bracket was in force on every bar the trade was
        # open. A live bracket exits on the FIRST doubly-fillable bar, so under
        # that precondition every such bar IS an exit bar. Attach the bracket
        # after the fill — `for trade in self.trades: trade.sl = ...`, which
        # runs after the broker has already walked the entry bar — and the
        # premise dies: the doubly-fillable bar passes with no contingent order
        # to fire, and the exit lands later on a narrower bar that reaches only
        # the stop. The count then falls as bracket fidelity gets WORSE.
        #
        # Measured live 2026-08-05, ES 1m, "hard stop 2 ticks below entry, take
        # profit 20 ticks above", 3,020 trades on identical bars: 0 ambiguous
        # exits for the run whose stop did not hold (61.8% of stop exits lost
        # more than 1R, worst −28.8R) against 31 for the run that honoured it.
        # The card printed "0 of 3020 exits landed on a bar where both your stop
        # and target were reachable" for the broken run, and a reader takes that
        # as a reliability score.
        #
        # So scan the HELD window and split the doubly-fillable bars in two:
        #   • the exit bar, when the run recorded a stop there → the engine
        #     resolved the tie against the strategy. That is `ambiguousExit`,
        #     unchanged, and the counterfactual/optimistic bound still applies.
        #   • every other one → the run did NOT resolve it pessimistically. It
        #     either did not exit (no bracket in force) or exited on the target
        #     (`trade.sl` then `trade.tp` queues the TP FIRST, so a late bracket
        #     also breaks ties in the strategy's favour). Both are invisible to
        #     `ambiguousCount`, both in the flattering direction, and both mean
        #     the count is a floor rather than a total.
        #
        # Fill tests are the engine's own, and STRICT (`low < stop`,
        # `high > limit` in `_process_orders`). Inclusive bounds would call a
        # bar whose low sits exactly ON the stop "the bracket was not in force",
        # which on a tick grid happens constantly — that is a false accusation,
        # not a disclosure. lib/stopOverrunDetector.ts is the other half of this
        # and reads the R-multiples instead; it is silent when the stop is
        # broken but never breached, which is exactly the case below.
        tp_price = entry_tps[row_i] if row_i < len(entry_tps) else None
        exit_type = exit_types[row_i] if row_i < len(exit_types) else "signal"
        fill_bar = getattr(closed_trades[row_i], "_qw_fill_bar", None) if row_i < len(closed_trades) else None
        ambiguous_exit = False
        counterfactual_return_pct: Optional[float] = None
        # ROUND 83 (P7), a MEDIUM. The engine can also break a tie the OTHER
        # way: re-assigning `trade.tp` after `trade.sl` puts the target first in
        # the queue, so the exit bar reached both levels and the run booked the
        # TARGET (2025-04-02 on EURUSD 1h: +2R booked where stop-first is -1R).
        # That bar used to count as "unresolved" under a note reading "the
        # backtest assumed the stop hit first", with the conservative bound equal
        # to the optimistic one. It is a tie the engine resolved in the
        # strategy's favour, and the conservative bound books its stop.
        target_tie_exit = False
        counterfactual_stop_return_pct: Optional[float] = None
        unresolved_bars = 0
        if sl_price is not None and tp_price is not None and n_bars:
            lo_i = max(0, min(entry_idx, n_bars - 1))
            hi_i = max(0, min(exit_idx, n_bars - 1))
            sl_f = float(sl_price)
            tp_f = float(tp_price)
            if hi_i >= lo_i:
                win_low = lows[lo_i:hi_i + 1]
                win_high = highs[lo_i:hi_i + 1]
                if sign > 0:  # long: sell-stop below, sell-limit above
                    both = (win_low < sl_f) & (win_high > tp_f)
                else:         # short: buy-stop above, buy-limit below
                    both = (win_high > sl_f) & (win_low < tp_f)
                n_both = int(both.sum())
                if n_both:
                    if bool(both[-1]) and exit_type == "stop":
                        ambiguous_exit = True
                        n_both -= 1
                        if entry_price:
                            tp_gross = sign * (tp_f / entry_price - 1.0)
                            counterfactual_return_pct = tp_gross - commission_paid + (dividend_pct or 0.0)
                    elif bool(both[-1]) and exit_type == "target":
                        target_tie_exit = True
                        n_both -= 1
                        if entry_price:
                            sl_gross = sign * (sl_f / entry_price - 1.0)
                            counterfactual_stop_return_pct = sl_gross - commission_paid + (dividend_pct or 0.0)
                    unresolved_bars = n_both
                    if fill_bar == "deferred" and bool(both[0]) and hi_i > lo_i:
                        unresolved_fill_bar_total += 1

        # Round r101 P4: a stop the strategy removed while the trade was open
        # (`stopRemovedBar`, the bar whose `next()` removed it), and the first
        # later bar that traded through it (`stopCrossedBar`, None if none did):
        # where that stop would have filled. Scanned from the bar after the
        # removal — the broker walked the removal bar with the stop in force — up
        # to the bar before a strategy's exit, whose close fills at the exit bar's
        # open ahead of any stop, or up to the last bar for an end-of-data exit,
        # whose stop the broker checked there before the engine's close. Strict,
        # as the broker's own stop test. Only on a trade whose stop was removed.
        removal = stop_removals[row_i] if row_i < len(stop_removals) else None
        stop_removed: Dict[str, Any] = {}
        if removal is not None and n_bars:
            gone_bar, level = int(removal[0]), float(removal[1])
            first_i = max(0, gone_bar + 1)
            last_i = min(exit_idx if exit_type == "end_of_data" else exit_idx - 1, n_bars - 1)
            crossed: Optional[int] = None
            if last_i >= first_i:
                hit = (lows[first_i:last_i + 1] < level) if sign > 0 else (highs[first_i:last_i + 1] > level)
                if bool(hit.any()):
                    crossed = first_i + int(np.argmax(hit))
            stop_removed = {"stopRemovedBar": gone_bar, "stopCrossedBar": crossed}

        trades_out.append({
            "entryIndex": entry_idx,
            "exitIndex": exit_idx,
            "entryPrice": entry_price,
            "exitPrice": exit_price,
            # Contracts (futures) or units (cash), always POSITIVE — `direction`
            # already carries the sign, and a consumer averaging sizes across a
            # long/short strategy would otherwise cancel them to nearly zero.
            "size": abs(size) / unit_scale if unit_scale else abs(size),
            "returnPct": ret,
            "grossReturnPct": gross_return_pct,
            "commissionPaid": commission_paid,
            "barsHeld": max(0, exit_idx - entry_idx),
            "direction": direction,
            "entryDate": str(df.index[min(entry_idx, len(df) - 1)]) if len(df) else None,
            "exitDate": str(df.index[min(exit_idx, len(df) - 1)]) if len(df) else None,
            "exitType": exit_type,
            "maePct": mae_pct,
            "mfePct": mfe_pct,
            "initialRiskPct": initial_risk_pct,
            "rMultiple": r_multiple,
            "ambiguousExit": ambiguous_exit,
            "counterfactualReturnPct": counterfactual_return_pct,
            # A target exit on a bar that also reached the stop, and its return
            # had the stop filled first (the conservative bound's reading).
            "targetTieExit": target_tie_exit,
            "counterfactualStopReturnPct": counterfactual_stop_return_pct,
            "unresolvedAmbiguousBars": unresolved_bars,
            # True when the bar this trade's limit/stop entry filled on reached
            # its stop or target at a moment the bar cannot place relative to
            # the fill, so the engine checked that level from the next bar.
            "fillBarDeferred": fill_bar == "deferred",
            # Dividends paid while held, a fraction of the entry notional, already
            # inside `returnPct`. Only on a run that carried dividends.
            **({"dividendPct": dividend_pct} if dividend_pct is not None else {}),
            # The borrow paid while short, a fraction of the entry notional, already inside `returnPct`. Only on a run
            # that asked for borrow (D181 P11).
            **({"borrowPct": borrow_pct} if borrow_pct is not None else {}),
            **stop_removed,
        })

    # Metrics — map backtesting.py's camelCase Series to our schema.
    count = len(trades_out)
    returns = [t["returnPct"] for t in trades_out]
    wins = [r for r in returns if r > 0]
    losses = [r for r in returns if r < 0]
    avg_return = float(np.mean(returns)) if returns else 0.0
    std_return = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    # Zero dispersion → Sharpe is UNDEFINED, not zero. Two ways to get here: a
    # single trade (you cannot estimate a standard deviation from one sample),
    # and every trade returning exactly the same. Emitting 0.0 for either states
    # "no risk-adjusted return" about a run that may have made +260.6% — observed
    # on a real buy-and-hold ES backtest, which reported "+260.6% / Sharpe 0.00".
    # Same defect Sortino had and already fixed three lines below; the UI renders
    # null as "—", exactly as it does for profitFactor and Sortino.
    per_trade_sharpe = (avg_return / std_return) if std_return > 0 else None

    # Trades-per-year from the bar span (mirrors lib/indicators.ts:1058-1080),
    # capped so a short intraday window can't inflate the annualized Sharpe (F28).
    trades_per_year = _estimate_trades_per_year(df, count)

    sharpe_annualized = (
        per_trade_sharpe * math.sqrt(trades_per_year) if per_trade_sharpe is not None else None
    )

    # Downside deviation for Sortino.
    downside = [min(r, 0.0) for r in returns]
    down_var = float(np.mean([x * x for x in downside])) if downside else 0.0
    # No losing trades → downside deviation is 0 → Sortino is UNDEFINED, not
    # zero. Emitting 0.0 ranked a flawless strategy below a mediocre one
    # (the UI renders null as "—", exactly as it already does for profitFactor).
    per_trade_sortino = (avg_return / math.sqrt(down_var)) if down_var > 0 else None
    sortino_annualized = (
        per_trade_sortino * math.sqrt(trades_per_year) if per_trade_sortino is not None else None
    )

    win_rate = (len(wins) / count) if count else 0.0
    profit_factor = (sum(wins) / abs(sum(losses))) if losses else (None if not wins else None)
    if profit_factor is None and wins:
        profit_factor = float("inf")

    max_dd = abs(_safe_float(stats.get("Max. Drawdown [%]", 0.0))) / 100.0
    # Three figures backtesting.py computes on the same account curve as the
    # drawdown above and the sidecar used to drop (quant-gap audit 2026-10-01):
    # the share of BARS with a position open, and the drawdown episodes'
    # length and mean depth. Durations are calendar time between the curve's
    # bars (an episode still open at the last bar runs to it). None, not 0,
    # where there is nothing to measure.
    exposure = _finite_or_none(stats.get("Exposure Time [%]"))
    avg_dd = _finite_or_none(stats.get("Avg. Drawdown [%]"))

    # Geometric (compounded) total return — matches lib/indicators.ts and the
    # equity curve. The old (1+mean)^count ignored return dispersion and diverged
    # from the TS engine for identical trades.
    # Calmar's numerator must be on the SAME basis as its denominator.
    # max_dd above comes from backtesting.py's account equity curve, but this
    # used to compound the per-TRADE price returns — two different quantities
    # whenever position size is not 100% of equity. On a BTC 1h run the account
    # fell 6.0% while the trades compounded to -9.35% (whole-unit sizing meant
    # only ~64% of equity was deployed), so the card printed Calmar -5.06 where
    # the displayed return and drawdown give -3.67, and no arithmetic on the
    # visible numbers could recover it. Use the account return, which is also
    # what the card shows as "Total return".
    account_return = stats.get("Return [%]")
    total_return = (
        float(account_return) / 100.0
        if account_return is not None and math.isfinite(_safe_float(account_return))
        else (float(np.prod([1.0 + r for r in returns]) - 1.0) if returns else 0.0)
    )
    # Annualize over the ELAPSED bar span, not count/trades_per_year:
    # trades_per_year is clamped to a ceiling of 2520, so the derived span was wrong at
    # both ends — 30 trades over 3 days annualized as ~4 days (Calmar ~1072),
    # and 2 trades over 10 years annualized over 2 years (5.4x overstated).
    # An empty trade list has no return to annualize. `calmarRatio` and
    # `profitFactor` already emit None here; `annualizedReturnPct` emitted 0.0,
    # which reads as "flat" rather than "undefined" to any consumer that is not
    # the card (exports, persisted runs, the iteration loop's fitness).
    if count == 0:
        years = None
    else:
        years = _bar_span_years(df) or (count / trades_per_year)
    # Below one month of elapsed time, compounding to a yearly rate produces a
    # figure with no interpretation — a 3-day window once yielded a Calmar of
    # 670,417,786. Report it as unavailable rather than inventing one. Matches
    # MIN_ANNUALIZATION_YEARS in lib/indicators.ts so the two engines agree.
    MIN_ANNUALIZATION_YEARS = 21.0 / 252.0
    if years is None or not math.isfinite(years) or years < MIN_ANNUALIZATION_YEARS:
        annualized_return = None
        calmar = None
    else:
        annualized_return = (1.0 + max(-0.999, total_return)) ** (1.0 / years) - 1.0
        # No drawdown → Calmar is undefined (division by zero), not zero.
        calmar = annualized_return / max_dd if max_dd > 0 else None

    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean([-l for l in losses])) if losses else 0.0
    # Expectancy = mean per-trade return (matches lib/indicators.ts). The old
    # winRate·avgWin − (1−winRate)·avgLoss charged scratch (0%) trades as losses.
    expectancy = avg_return

    # Consec streaks.
    max_cw = max_cl = cur_w = cur_l = 0
    for r in returns:
        if r > 0:
            cur_w += 1; cur_l = 0
            if cur_w > max_cw: max_cw = cur_w
        elif r < 0:
            cur_l += 1; cur_w = 0
            if cur_l > max_cl: max_cl = cur_l
        else:
            # A break-even trade is neither a win nor a loss and breaks both runs (the kit's max_losing_streak).
            cur_w = cur_l = 0
    # Longest run of trades below an earlier peak of the running total, the start a peak (the kit's longest_underwater).
    uw_eq = uw_peak = 0.0
    longest_uw = uw_run = 0
    for r in returns:
        uw_eq += r
        if uw_eq < uw_peak:
            uw_run += 1
        else:
            uw_peak, uw_run = uw_eq, 0
        if uw_run > longest_uw: longest_uw = uw_run

    # Equity + drawdown curves — use the equity series from _strategy if present.
    equity_curve: List[float] = []
    drawdown_curve: List[float] = []
    # The raw value `equity_curve` is normalized BY, kept so the run's starting
    # cash can be expressed in the same units (see _account_conservation_failure).
    equity_anchor: Optional[float] = None
    equity_series = stats.get("_equity_curve")
    if isinstance(equity_series, pd.DataFrame):
        eq = equity_series["Equity"].tolist() if "Equity" in equity_series.columns else []
        if eq:
            start = eq[0] if eq[0] else 1.0
            equity_anchor = _safe_float(start)
            equity_curve = [_safe_float(v) / _safe_float(start) if start else 1.0 for v in eq]
            peak = equity_curve[0] if equity_curve else 1.0
            for v in equity_curve:
                if v > peak: peak = v
                drawdown_curve.append((peak - v) / peak if peak > 0 else 0.0)

    # ── Per-trade ACCOUNT return ──────────────────────────────────────────────
    # `returnPct` above is a PRICE return: sign * (exit/entry - 1) net of
    # commission. It carries no position size, so on a futures run it is smaller
    # than what actually happened to the account by the whole leverage factor.
    #
    # Everything headline — max drawdown, net return, annualized return — is
    # measured on the ACCOUNT equity curve instead. Consumers that compounded
    # `returnPct` were therefore describing a different, unlevered account than
    # the card beside them. Measured on a real NQ 15m run (1,078 trades): the
    # card reported an 84.7% max drawdown while a 10,000-path bootstrap of the
    # same trades put its WORST case at 53.8%, and the realized curve sat below
    # the 5th percentile band for 43% of the run — impossible for a correct
    # resample of the same trades.
    #
    # Computed here, against the FULL-resolution equity series, because this is
    # the only place that still has it: the curve shipped to the client is
    # downsampled a few lines below and its indices no longer line up with
    # entryIndex/exitIndex.
    #
    # The BASELINE is the bar BEFORE the entry bar, not the entry bar itself.
    # `equity_curve[i]` is the account marked at the CLOSE of bar i, and a market
    # order placed on bar i-1 fills at the OPEN of bar i — so equity_curve[entry]
    # already contains the trade's first-bar P&L. Measuring from it silently
    # dropped that leg and, on a one-bar hold, measured a window disjoint from
    # the trade: an ES up-day strategy (932 trades, 2016-2026) whose account
    # ended -46.1% produced a per-trade series compounding to -5.7%, and the
    # bootstrap built on it reported 42% profitable paths and a 29% median max
    # drawdown beside a card reading -46.1% / 79.2%. With `entry - 1` the chain
    # telescopes: prod(1 + accountReturnPct) reproduces the equity curve's own
    # endpoint exactly, because the account is flat between one exit and the
    # next entry.
    #
    # And that identity is now ASSERTED at emission — see
    # `_account_conservation_failure`. It is the only place the run can be
    # checked against the full-resolution curve, and a series that fails it is
    # nulled outright rather than shipped, because every consumer downstream
    # treats the field as authoritative.
    account_warning: Optional[str] = None
    if equity_curve:
        _eq_n = len(equity_curve)
        # The account BEFORE bar 0, in the curve's normalized units. Only a
        # trade that OPENED on bar 0 can tell this apart from equity_curve[0],
        # and for that trade the difference is the whole bug: bar 0's close
        # already contains its first-bar P&L. None when the caller supplied no
        # starting cash — such a run is withheld by the check below rather than
        # baselined on the wrong bar.
        _initial: Optional[float] = None
        if engine_cash is not None and equity_anchor and equity_anchor > 0:
            _c = _safe_float(engine_cash)
            if math.isfinite(_c) and _c > 0:
                _initial = _c / equity_anchor
        for _t in trades_out:
            _ei = _t.get("entryIndex")
            _xi = _t.get("exitIndex")
            _acct = None
            if isinstance(_ei, int) and isinstance(_xi, int):
                _a = (
                    _initial
                    if _ei <= 0 and _initial is not None
                    else equity_curve[max(0, min(_ei - 1, _eq_n - 1))]
                )
                _b = equity_curve[max(0, min(_xi, _eq_n - 1))]
                # A wiped-out account divides by zero; leave it undefined rather
                # than emitting an infinity that would poison a bootstrap.
                if _a and math.isfinite(_a) and math.isfinite(_b) and _a > 0:
                    _acct = _b / _a - 1.0
            _t["accountReturnPct"] = _acct

        account_warning = _account_conservation_failure(trades_out, equity_curve, _initial)
        if account_warning:
            # All-or-nothing: never ship a series that failed the identity, and
            # never ship a partial one (downstream would silently compound two
            # scales into one path).
            for _t in trades_out:
                _t["accountReturnPct"] = None

    dates = [str(idx) for idx in df.index] if len(df) else []

    # B2: bound the per-bar curves so a 500k-bar run can't return a 30-50MB
    # payload that OOMs the worker. Same cap → same stride → still aligned.
    # ROUND 79 (P1): every calendar month's last bar survives (see
    # _downsample_curve) — `dates` is downsampled LAST, so all three read the
    # full-resolution dates. The maximum drawdown's trough and its peak survive
    # too, read off the full-resolution drawdown held here for all three.
    full_drawdown = drawdown_curve
    equity_curve = _downsample_curve(equity_curve, dates=dates, drawdown=full_drawdown)
    drawdown_curve = _downsample_curve(drawdown_curve, dates=dates, drawdown=full_drawdown)
    dates = _downsample_curve(dates, dates=dates, drawdown=full_drawdown)

    metrics = {
        "count": count,
        "avgReturn": avg_return,
        # sharpeLike shares the undefined case — it is the same ratio, scaled.
        "sharpeLike": (
            per_trade_sharpe * math.sqrt(max(1, count)) if per_trade_sharpe is not None else None
        ),
        "sharpeAnnualized": sharpe_annualized,
        # A ZERO-TRADE run has no trade frequency. `trades_per_year` is also the
        # annualization FACTOR (Sharpe and Sortino scale by its square root),
        # and with no trades that factor falls back to 252 — the trading-day
        # constant. Exposing the factor under a frequency name put
        # `tradesPerYear: 252` on cards reading `trades: 0`, which two round-18c
        # legs (P1, P2) read as a claim that the strategy trades daily. Every
        # sibling metric already goes null there; this one leaked.
        # …and ONE trade gives no rate either: a single trade over the span is
        # a count, not a measured frequency. Round 19 (P5) shipped 252 on a one-trade run through the
        # TypeScript engine for the same reason. None, not 0.0 — zero trades a
        # year is a measurement; "not estimable from one trade" is not.
        "tradesPerYear": (trades_per_year if count >= 2 else (0.0 if count == 0 else None)),
        "winRate": win_rate,
        "profitFactor": profit_factor if (profit_factor is None or math.isfinite(profit_factor)) else None,
        "maxDrawdownPct": max_dd,
        "sortinoRatio": (per_trade_sortino * math.sqrt(max(1, count))) if per_trade_sortino is not None else None,
        "sortinoAnnualized": sortino_annualized,
        "calmarRatio": calmar,
        # Surfaced so Calmar is reproducible on screen: Calmar = this / |maxDD|.
        # Without it the card showed only TOTAL return and the ratio could not
        # be checked against anything displayed.
        # NOT _safe_float: that coerces None to 0.0, which the card would
        # render as "0.0%" — a fabricated figure where we mean "unavailable".
        "annualizedReturnPct": annualized_return,
        # Mirrors lib/indicators.ts. Sharpe/Sortino/tradesPerYear scale by
        # sqrt(trades_per_year) off the same span, so when the span is too
        # short to annualize a return it is too short to annualize those too.
        "shortWindow": annualized_return is None,
        "avgWin": avg_win,
        "avgLoss": avg_loss,
        "expectancy": expectancy,
        "maxConsecWins": max_cw,
        "maxConsecLosses": max_cl,
        "longestUnderwater": longest_uw,
        "exposureTimePct": (exposure / 100.0) if exposure is not None else None,
        "avgDrawdownPct": (abs(avg_dd) / 100.0) if avg_dd is not None else None,
        "maxDrawdownDurationDays": _timedelta_days(stats.get("Max. Drawdown Duration")),
        "avgDrawdownDurationDays": _timedelta_days(stats.get("Avg. Drawdown Duration")),
    }

    # With no trades there is no win rate, no Sharpe and no drawdown — printing
    # "0 trades, 0.0% win rate, annualized Sharpe 0.00, max DD 0.0%" states four
    # measurements that do not exist, and this string is persisted on the run.
    if count == 0:
        summary = (
            "Python backtest: 0 trades. No win rate, Sharpe or drawdown can be "
            "computed from an empty trade list — the strategy never entered."
        )
    else:
        summary = (
            f"Python backtest: {count} {'trade' if count == 1 else 'trades'}, "
            f"{win_rate*100:.1f}% win rate, "
            f"annualized Sharpe "
            f"{'undefined (needs 2+ trades with differing returns)' if sharpe_annualized is None else format(sharpe_annualized, '.2f')}, "
            f"max DD {max_dd*100:.1f}%."
        )

    # Intrabar ambiguity summary — see intrabar-contract.md. bracketTrades is
    # the at-risk population (both sl & tp set); ambiguousCount of those landed
    # on an exit bar where the recorded stop and the target were both
    # reachable, so the pessimistic stop-first assumption is a guess, not a
    # certainty. conservative == the headline metrics (recorded returns);
    # optimistic swaps in each ambiguous trade's counterfactual target-hit
    # return, holding every other trade (and all timing) fixed — a one-sided
    # sensitivity bound, not a re-simulation.
    #
    # unresolvedBars is the PRECONDITION for reading any of that as a
    # reliability score (see the per-trade block above). Zero means every
    # doubly-fillable bar these trades held through produced an exit, so
    # ambiguousCount is the total. Non-zero means the bracket was not in force
    # on some of them, ambiguousCount is only a floor, and a LOW count is
    # evidence of missing protection rather than of clean fills.
    intrabar_ambiguity: Optional[Dict[str, Any]] = None
    bracket_trades = sum(
        1 for row_i in range(count)
        if row_i < len(entry_sls) and row_i < len(entry_tps)
        and entry_sls[row_i] is not None and entry_tps[row_i] is not None
    )
    # How many exits the bracket ACTUALLY resolved. `bracket_trades` counts
    # entries that had both levels ATTACHED, which is not the same thing and was
    # read as if it were: round 69 (P9), a BLOCKER, shipped
    # `bracketTrades: 225` beside `exitTypeCounts: {"signal": 225}` and a note
    # reading "the backtest assumed the stop hit first" — a mechanism that never
    # ran once, because not one exit was a stop or a target. Two fields in one
    # payload asserting opposite things about the same 225 exits, and the one
    # written in English was the wrong one.
    bracket_exits = sum(
        1 for row_i in range(count)
        if row_i < len(exit_types) and exit_types[row_i] in ("stop", "target")
    )
    if bracket_trades > 0:
        # Ties the engine resolved to the stop, and ties it resolved to the
        # target (round 83, P7) — both are exits on a bar that reached both.
        stop_ties = sum(1 for t in trades_out if t["ambiguousExit"])
        target_ties = sum(1 for t in trades_out if t["targetTieExit"])
        ambiguous_count = stop_ties + target_ties
        fraction = ambiguous_count / max(count, 1)
        optimistic_returns = [
            t["counterfactualReturnPct"] if t["ambiguousExit"] and t["counterfactualReturnPct"] is not None
            else t["returnPct"]
            for t in trades_out
        ]
        # The conservative bound books the STOP on every tie. Without a target
        # tie that is exactly the recorded run, so the headline stays the bound.
        conservative = (
            {"winRate": win_rate, "profitFactor": metrics["profitFactor"], "expectancy": expectancy}
            if target_ties == 0
            else _win_rate_pf_expectancy([
                t["counterfactualStopReturnPct"] if t["targetTieExit"] and t["counterfactualStopReturnPct"] is not None
                else t["returnPct"]
                for t in trades_out
            ])
        )
        optimistic = _win_rate_pf_expectancy(optimistic_returns)
        unresolved_bars_total = sum(t["unresolvedAmbiguousBars"] for t in trades_out)
        unresolved_trades = sum(1 for t in trades_out if t["unresolvedAmbiguousBars"])
        if bracket_exits == 0:
            # Say the thing the numbers say. A stop and a target were attached
            # to every entry and NEITHER ended a single trade, so there is no
            # tie for the engine to have broken and nothing here is a
            # reliability statement about the bracket — it is evidence the
            # bracket never bound. See `detectDegenerateHoldingPeriod`, which
            # reports the holding period behind it.
            note = (
                f"Not one of these {count} exits was a stop or a target: a stop and a target were "
                f"attached to all {bracket_trades} entries and something else closed every trade, so "
                "these levels did not determine a single exit and this run does not test them. "
                "There was no stop-versus-target tie for the engine to break, and the bounds below "
                "are identical for that reason — they are not a reliability finding."
            )
        elif target_ties == 0:
            note = (
                f"{ambiguous_count} of {count} exits landed on a bar where both your "
                "stop and target were reachable; the backtest assumed the stop hit "
                "first. Optimistic bounds hold trade timing fixed — not a re-run."
            )
        else:
            note = (
                f"{ambiguous_count} of {count} exits landed on a bar where both your "
                f"stop and target were reachable. The backtest booked the stop on {stop_ties} "
                f"and the TARGET on {target_ties}: the target order had been placed after the "
                "stop — as happens when the code re-assigns `trade.tp` after `trade.sl` while "
                "the trade is open — which puts it first in the engine's queue, so "
                f"{'that tie' if target_ties == 1 else 'those ties'} went the strategy's way. "
                "The conservative bound books the stop on every tie and the optimistic one the "
                "target; both hold trade timing fixed — not a re-run."
            )
        if unresolved_bars_total:
            note += (
                f" That count is NOT exhaustive on this run: on {unresolved_bars_total} "
                f"further bar(s), across {unresolved_trades} trade(s), both your stop "
                "and your target would have filled while the trade was open and the run "
                "did not exit on the stop — so "
                + (
                    "the levels were reachable and were not acted on"
                    if bracket_exits == 0
                    else "the count above is a floor, not a total"
                )
                + ", and a low number is not evidence of clean fills."
            )
            # Round 81 (P1, P3, P5): this blamed "a bracket attached AFTER the
            # fill" on code that passed `sl=`/`tp=` on a limit order, and the
            # bars were the ENGINE's — a limit/stop fill bar it did not check.
            # Since v9 it checks every fill bar it can order; the ones it
            # cannot are counted apart and named for what they are.
            late_bars = unresolved_bars_total - unresolved_fill_bar_total
            if unresolved_fill_bar_total:
                note += (
                    f" {unresolved_fill_bar_total} of those bar(s) are the bar a limit or stop entry "
                    "filled on, which reached the stop and the target at moments the bar cannot place "
                    "relative to the fill, so the engine checked both from the next bar."
                )
            if late_bars:
                note += (
                    (f" The usual cause of the other {late_bars} bar(s)" if unresolved_fill_bar_total else " The usual cause")
                    + " is a bracket attached AFTER the fill: setting `trade.sl` in a loop over "
                    "`self.trades` leaves the entry bar unprotected AND queues the target "
                    "ahead of the stop, so ties break in the strategy's favour. Passing "
                    "`sl=`/`tp=` to the order itself puts the bracket in force on the bar "
                    "the entry fills."
                )
        intrabar_ambiguity = {
            "totalTrades": count,
            "bracketTrades": bracket_trades,
            # Entries that CARRIED a bracket vs exits the bracket RESOLVED. The
            # gap between the two is the round-69 defect made readable.
            "bracketExits": bracket_exits,
            "ambiguousCount": ambiguous_count,
            # How the engine resolved those ties (round 83, P7).
            "stopTies": stop_ties,
            "targetTies": target_ties,
            "fraction": fraction,
            # Bars the exit-bar count structurally cannot see. See the block above.
            "unresolvedBars": unresolved_bars_total,
            "unresolvedTrades": unresolved_trades,
            "conservative": conservative,
            "optimistic": optimistic,
            "note": note,
        }

    return {
        "trades": trades_out,
        "metrics": metrics,
        "summary": summary,
        # Realized position sizing. Futures are margin instruments and this
        # engine's default account is $100,000, so one ES contract (~$282k of
        # exposure) is ~2.8x levered before a strategy does anything unusual.
        # Every headline number inherits that, and nothing used to say so.
        "leverage": _leverage_block(stats, cash, multiplier),
        # Entry orders requested, filled and cancelled (and why), on every run.
        "orderFills": _order_fills_block(stats, multiplier, margin),
        # Signals refused because their stop/target sat on the wrong side of the
        # entry. Null when none were — present only when the run is NOT the
        # strategy as literally written, which the card and prose must say.
        "bracketGuard": _bracket_payload(stats),
        "equityCurve": equity_curve,
        "drawdownCurve": drawdown_curve,
        "dates": dates,
        "intrabarAmbiguity": intrabar_ambiguity,
        # Why `accountReturnPct` is absent from every trade on this run. Null
        # when the series passed conservation and is present. Consumers that
        # fall back to price returns (lib/monteCarlo.ts, lib/propFirmReplay.ts)
        # already do so silently; this is the sentence that says which account
        # they ended up describing.
        "accountReturnWarning": account_warning,
        # Fill bars of limit/stop entries that reached the trade's own stop or
        # target: "checked" were ordered by the bar and acted on there;
        # "deferred" could not be, and were checked from the next bar. See
        # `_fill_bar_exit_strategy`.
        "fillBarExits": {
            "checked": sum(1 for t in closed_trades if getattr(t, "_qw_fill_bar", None) == "checked"),
            "deferred": sum(1 for t in closed_trades if getattr(t, "_qw_fill_bar", None) == "deferred"),
        },
    }


# ─── HTTP endpoints ────────────────────────────────────────────────────────
@app.get("/health")
def health() -> Dict[str, Any]:
    # 2026-07-27: a stale sidecar process running the broken Python 3.14 numeric
    # stack answered /health with {"ok": true} while every rolling indicator it
    # produced was silently all-NaN. Health that ignores whether the maths works
    # is worse than no health check — it actively certifies a broken process.
    #
    # 2026-07-28: the same lesson, one layer over. /health answered 200 {"ok":
    # true} while every /run returned 503, because /run sits behind
    # require_token and /health did not consult that gate at all. A token
    # rotation or a missed env var on a redeploy therefore took 100% of
    # backtests offline with the readiness probe still green. Report whether
    # the code-execution endpoints are actually serviceable, not merely whether
    # the process is answering.
    locked = not _AUTH_TOKEN and not _DEV_OPEN
    return {
        "ok": NUMERIC_STACK_ERROR is None and not locked,
        "service": "qw-pybt",
        "version": app.version,
        "backtesting": __import__("backtesting").__version__,
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        # True when /run and /analyze would answer 503 for every caller.
        "executionLocked": locked,
        # 2026-10-17 (docs/AGENT-API-DESIGN-2026-10-17.md §3): the syscall backstop turns itself off when its boot
        # self-test fails, and only a log line said so — nothing a health check or a readiness run could see. Report it.
        "seccompActive": _SECCOMP_ACTIVE,
        **({"error": NUMERIC_STACK_ERROR} if NUMERIC_STACK_ERROR else {}),
        **(
            {"error": "PYTHON_BACKTESTER_TOKEN is not set — code execution is locked"}
            if locked and not NUMERIC_STACK_ERROR
            else {}
        ),
    }


# D181 S1 (the court freeze): which build of the engine answered, so a frozen run can be replayed on exactly it. Nothing in the
# image can know its own digest, so both come from the deploy: QW_ENGINE_GIT_SHA (a build arg baked into the image, see the
# Dockerfile) and QW_ENGINE_IMAGE_DIGEST (set on the machine after the image is pushed), with Fly's FLY_IMAGE_REF read when it
# carries a digest. A value not in its exact form is null: the freeze refuses rather than pin an engine it can't name.
def _engine_build() -> Dict[str, Any]:
    import re

    sha = (os.environ.get("QW_ENGINE_GIT_SHA") or "").strip().lower()
    digest = (os.environ.get("QW_ENGINE_IMAGE_DIGEST") or "").strip().lower()
    ref = os.environ.get("FLY_IMAGE_REF") or ""
    if not digest and "@sha256:" in ref:
        digest = "sha256:" + ref.split("@sha256:", 1)[1].strip().lower()
    # A placeholder (one hex digit repeated, as a deploy template leaves) names no build: null, like a malformed value.
    def _real(v: str, pattern: str, prefix: str = "") -> Optional[str]:
        return v if re.fullmatch(pattern, v) and len(set(v[len(prefix):])) > 1 else None

    return {
        "engine_git_sha": _real(sha, r"[0-9a-f]{40}"),
        "image_digest": _real(digest, r"sha256:[0-9a-f]{64}", "sha256:"),
    }


@app.get("/version", dependencies=[Depends(require_token)])
def version() -> Dict[str, Any]:
    return _engine_build()


@app.get("/source")
def source() -> Dict[str, Any]:
    url = _source_url()
    base = {
        "ok": True,
        "service": "qw-pybt",
        "license": "AGPL-3.0-or-later",
        "sourceUrl": url,
    }
    if url:
        return {**base, "message": "This service is free software under the GNU AGPL v3. Its source is at sourceUrl."}
    return {
        **base,
        "message": "This is the QuantWright backtest service. It runs backtests over HTTP and is licensed under the GNU AGPL v3. "
        "The address of its source has not been set on this deployment, so none is served here. Ask the operator for the source.",
    }


@app.post("/run", dependencies=[Depends(require_token)])
def run(req: RunRequest, http_req: Request) -> JSONResponse:
    # /run is the heavy endpoint (up to 45s CPU + ~555M peak); cap it — but at
    # a level ABOVE real capacity, not below it. At hard_limit=3 concurrent and
    # up to 45s each, one machine cannot legitimately serve much beyond 60/min,
    # so 60 still bounds a token-holding attacker while no longer throttling the
    # entire user base collectively (all app traffic shares Vercel's egress IP —
    # see the _RATE_LIMIT_BUCKETS comment).
    _rate_limit_check(http_req, "run", max_per_minute=60)
    # Lane P stage 2 (5): a run that requires the syscall backstop where it is not armed does not start.
    if req.requireSeccomp and not _sandbox_armed():
        return JSONResponse(status_code=503, content={"ok": False, "seccompUnavailable": True, "error": "the syscall backstop is not armed on this engine"})
    started = time.time()
    ip = http_req.headers.get("x-forwarded-for", http_req.client.host if http_req.client else "-")
    body_hash = hashlib.sha256(req.code.encode("utf-8")).hexdigest()[:12]
    # Captured because step 5 RELEASES req.ohlcv — len() is 0 after that point.
    n_bars = len(req.ohlcv)
    log.info("run start ip=%s bars=%d code=%s", ip, n_bars, body_hash)

    # ── 1. Parse-time AST guard ────────────────────────────────────────────
    try:
        _ast_safety_check(req.code)
    except SyntaxError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Python syntax error: {e.msg}"})
    except ValueError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(e)})

    # ── 2. RestrictedPython compile ────────────────────────────────────────
    try:
        compiled = _compile_strategy(req.code)
    except SyntaxError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Restricted compile failed: {e.msg}"})

    # ── 3. Exec in sandbox ─────────────────────────────────────────────────
    sandbox = _build_sandbox_globals()
    try:
        exec(compiled, sandbox)  # noqa: S102 — sandboxed via RestrictedPython + allowlist
    except ImportError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Sandbox import denied: {e}"})
    except Exception as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Strategy module failed to load: {e}"})

    # ── 4. Extract the Strategy subclass ───────────────────────────────────
    try:
        StrategyCls = _extract_strategy_class(sandbox)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(e)})

    # ── 4.5. C3: discover + (optionally) override strategy params ─────────
    # Discovery re-parses the same source already validated by the AST guard
    # above. Overrides are applied to the class BEFORE Backtest instantiation
    # so every next() call sees the new value; only names discovery found are
    # settable (SECURITY — never setattr an arbitrary caller-supplied name).
    discovered_params = _discover_strategy_params(req.code, StrategyCls.__name__)
    if req.params:
        try:
            _apply_strategy_params(StrategyCls, discovered_params, req.params)
        except ValueError as e:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(e)})
    strategy_params_payload = _strategy_params_response(discovered_params, req.params)

    # ── 5. Build the OHLCV DataFrame ───────────────────────────────────────
    try:
        df = _ohlcv_to_dataframe(req.ohlcv)
    except BarOrderError as e:
        return _bar_order_refusal(e)
    # The parsed bars are dead the moment the frame exists, and they are by far
    # the largest object in the request: `List[OhlcvBar]` with extra='allow' is
    # one model plus one extras dict per bar (see RunRequest.ohlcv). Holding
    # them for the rest of the request costs ~340MB at 200k bars that nothing
    # reads. Measured resident-during-engine 574MB -> 235MB.
    #
    # This also lands BEFORE _run_isolated forks below. Where fork isolation is
    # active (Linux only — see _CAN_FORK_ISOLATE) the child inherits parent
    # memory, so it does not carry them either. Not measured: dev is macOS,
    # which takes the thread-timeout fallback and never forks.
    #
    # Anything downstream needing the count uses `n_bars`, captured above.
    req.ohlcv.clear()
    # A broken rolling kernel makes every indicator NaN and every strategy
    # report zero trades — a true statement about a false cause. Refuse.
    if NUMERIC_STACK_ERROR:
        raise HTTPException(status_code=503, detail=NUMERIC_STACK_ERROR)
    if len(df) < 50:
        return JSONResponse(status_code=400, content={"ok": False, "error": "need at least 50 bars for a meaningful backtest"})
    # Warm-up bars lead the frame; the tested window is what follows them.
    trade_from = int(req.tradeFromIndex or 0)
    if req.forwardTrack and trade_from <= 0:
        return JSONResponse(status_code=400, content={"ok": False, "error": "forwardTrack needs warm-up bars before the window (tradeFromIndex > 0)"})
    if req.forwardTrack and len(df) - trade_from < 1:
        return JSONResponse(status_code=400, content={"ok": False, "error": "need at least 1 bar after the warm-up for a forward-tracking run"})
    if not req.forwardTrack and trade_from > 0 and len(df) - trade_from < 50:
        return JSONResponse(status_code=400, content={"ok": False, "error": "need at least 50 bars after the warm-up for a meaningful backtest"})

    # ── 6. Run backtest with a wall-clock cap ──────────────────────────────
    # Slippage modeling: backtesting==0.3.3 has no `spread` param, so slippage
    # is folded into commission.
    #
    # This comment used to claim the combined figure was "charged on entry AND
    # exit, like commission" and therefore conservative. It is not. Measured on
    # a flat market — where a round trip has no price move and its entire P&L is
    # cost — a 10bp figure cost 0.10%, not 0.20%: backtesting.py adjusts the
    # ENTRY fill and closes at the unadjusted price, so the combined rate is
    # charged ONCE per round trip.
    #
    # That is right for commission, which lib/defaultCosts.ts expresses as a
    # ROUND-TURN dollar figure ($4 RT on ES). It is wrong for slippage, which is
    # one tick and is documented as PER SIDE in three places (this comment,
    # lib/backtester.ts, lib/costModels.ts) — you cross the spread going in and
    # again coming out. So slippage was delivered at half the modelled cost:
    # an ES round turn came to $16.50 against the $29.00 the model describes
    # ($4 commission + $12.50 a side), and every return was overstated by the
    # missing half.
    #
    # Doubling it charged one tick per side — as long as the combined rate was
    # applied at all. Round 34 found it was not on bracket exits: folded into
    # the entry fill, the cost was cancelled by any stop or target anchored to
    # `trade.entry_price`. The rate is now split per side and debited from cash
    # by `_cost_charged_strategy`; the engine sees raw fills.
    _commission = max(0.0, min(0.01, float(req.commission)))
    _slippage = max(0.0, min(0.005, float(req.slippage)))
    # Round 34 (P3): the combined rate is no longer handed to backtesting.py.
    # Folded into the fill price it was cancelled by any bracket anchored to
    # `trade.entry_price` (see `_cost_charged_strategy`). The engine runs with
    # raw fills and the wrapper debits cash: commission plus one side of
    # slippage when the trade opens, the other side of slippage when it closes.
    entry_cost_frac = min(_commission + _slippage, 0.02)
    exit_cost_frac = min(_slippage, 0.02)
    # C5: {bar: amount per unit} on the frame's own indices; empty on a price
    # return. The ledger is filled by the run (inside the isolated child).
    dividend_bars = _dividends_by_bar(req.dividends, len(df))
    dividend_ledger: List[Tuple[int, float]] = []
    _spread_raw = float(req.spreadPerFill or 0.0)
    spread_per_fill = _spread_raw if math.isfinite(_spread_raw) and _spread_raw > 0 else 0.0
    # Round 98 (P1): a flat fee in dollars on every fill; 0 when the request sends none (see `_cost_charged_strategy`).
    _flat_raw = float(req.perFillUsd or 0.0)
    per_fill_usd = _flat_raw if math.isfinite(_flat_raw) and _flat_raw > 0 else 0.0
    # D181 P11: the borrow rate a short pays a year; 0 when the request sends none (see `_borrow_charged_strategy`).
    _borrow_raw = float(req.borrowRatePerYear or 0.0)
    borrow_rate = _borrow_raw if math.isfinite(_borrow_raw) and _borrow_raw > 0 else 0.0
    if borrow_rate and not isinstance(df.index, pd.DatetimeIndex):
        return JSONResponse(status_code=400, content={"ok": False, "error": "a borrow rate needs dated bars: the days a short is held are counted from them"})

    # Run AND adapt inside the (isolated) call so the only value crossing the
    # process boundary is the picklable result dict — backtesting.py `stats`
    # carry the exec-defined Strategy class and cannot be pickled (B1).
    def _do_run(strategy_cls: Any = None) -> Dict[str, Any]:
        # The release dates this run may read (`qw_features.events`), set here —
        # inside the isolated call — so a forked child or a timeout thread has
        # them, and no other request's run can see them.
        # `strategy_cls`: a traced run (traceBars) hands the class whose `if` tests are read; every other run is the request's.
        events_token = qw_events._activate(req.events)
        try:
            result = _do_run_inner(strategy_cls or StrategyCls)
            if req.events is not None:
                # Which dates the strategy actually read: the card names their source.
                result["eventsUsed"] = qw_events._used()
            return result
        finally:
            qw_events._RUN.reset(events_token)

    def _do_run_inner(strategy_cls: Any) -> Dict[str, Any]:
        # F7: record the real exit reason (stop/target/signal/end_of_data) per
        # trade as it closes — the `_trades` DataFrame carries no exit-reason and
        # backtesting.py clears fired SL/TP orders, so we hook the broker close.
        exit_types: List[str] = []
        entry_sls: List[Optional[float]] = []
        entry_tps: List[Optional[float]] = []
        # Round r101 P4: (bar, level) of a stop the strategy removed from an open trade.
        stop_removals: List[Optional[Tuple[int, float]]] = []
        # Contract sizing FIRST (it overrides buy/sell), then the exit-reason
        # hooks on top — the latter wraps the broker, not the order API, so the
        # two compose in either order, but this keeps the sized class the base.
        # max(1.0, ...) clamped away every sub-1 contract (MBT/MET 0.1, MYM
        # 0.5), so those overstated P&L by 10x / 2x. Only reject non-positive
        # or non-finite values.
        _raw_mult = float(getattr(req, "multiplier", 1.0) or 1.0)
        contract_multiplier = _raw_mult if math.isfinite(_raw_mult) and _raw_mult > 0 else 1.0
        # Crypto trades in fractions of a coin (round 81, P3) — see `_unit_scales`.
        fractional = bool(req.fractionalUnits) and contract_multiplier == 1.0
        # Futures are margin instruments: one ES contract is ~$330k of notional
        # against a $100k account, which a cash-only model cannot hold at all
        # (the order simply never fills). A cash instrument runs on cash, 1:1,
        # unless the trader stated a leverage — then on that leverage's margin.
        # Sub-1 multipliers (MBT/MET 0.1, MYM 0.5) shrink notional rather than
        # grow it, so they need no margin relief and keep the cash model.
        stated_leverage = float(req.leverage)
        if contract_multiplier > 1.0:
            engine_margin = DEFAULT_FUTURES_MARGIN
        elif contract_multiplier == 1.0 and math.isfinite(stated_leverage) and stated_leverage > 1.0:
            engine_margin = 1.0 / stated_leverage
        else:
            engine_margin = 1.0
        # Two-sided waiting entries under single-position rules (round 88, P3).
        base_cls = _oco_entry_strategy(strategy_cls) if int(req.pyramiding) <= 1 else strategy_cls
        sized = _contract_sized_strategy(
            base_cls, contract_multiplier, fractional,
            cash_leverage=(1.0 / engine_margin) if contract_multiplier == 1.0 else 1.0,
            pyramiding=int(req.pyramiding), fractions_of_equity=bool(req.fractionsOfEquity),
        )
        # Costs are debited from cash at fill time, on top of the sized class
        # so the charge lands after the sizing wrapper's equity-before reading.
        costed = _cost_charged_strategy(
            sized, entry_cost_frac, exit_cost_frac, spread_per_fill,
            per_fill_usd=per_fill_usd, cash_scale=_unit_scales(contract_multiplier, fractional)[1],
        )
        # D181 P11: the borrow a short pays, debited from cash as it closes; the class untouched without a rate.
        borrow_fracs: List[Tuple[float, float]] = []
        costed = _borrow_charged_strategy(costed, borrow_rate, borrow_fracs)
        # Dividends credited to cash at the start of each ex-date bar (C5).
        credited = _dividend_credited_strategy(costed, dividend_bars, dividend_ledger)
        # Guard sits ABOVE sizing so it sees the strategy's own sl/tp before any
        # size scaling, and below the exit-reason hooks so a skipped order never
        # reaches the broker at all.
        guarded = _bracket_guard_strategy(credited)
        # A stop the fill bar of a limit/stop entry certainly reached is acted
        # on there, not a bar late (round 81 — see `_fill_bar_exit_strategy`).
        fill_bar = _fill_bar_exit_strategy(guarded)
        wrapped = _exit_reason_strategy(fill_bar, len(df) - 1, exit_types, entry_sls, entry_tps, stop_removals)
        # Above everything that sizes, costs and labels an order, so its close is
        # an ordinary one; below the warm-up gate. See `_early_close_flat_strategy`.
        early_close_flat = _early_close_flat_bars(df.index, list(req.flatOnEarlyClose))
        session_end_flat = _session_end_flat_bars(df.index) if req.flatAtSessionEnd else {}
        wrapped = _early_close_flat_strategy(wrapped, {**early_close_flat, **session_end_flat})
        # Outermost, so a warm-up signal never reaches any wrapper's counters.
        wrapped = _trade_from_strategy(wrapped, trade_from)
        # Above even that, so no wrapper sees a `from_fill(...)` marker: a stop
        # or target stated from the entry is set from the fill (engine v10).
        wrapped = _fill_anchored_strategy(wrapped)
        # ROUND 85 (P14): an exception names the object's class, and that was
        # the outermost engine wrapper — "'_ExitReasonStrategy' object has no
        # attribute 'update_trailing_state'" to a trader whose class is SmaStop.
        wrapped.__name__ = wrapped.__qualname__ = strategy_cls.__name__
        # Hoisted so the conservation check baselines a bar-0 entry on the cash
        # the ENGINE actually ran with, not on `req.cash` (which is neither
        # floored nor scaled). One expression, no drift.
        engine_cash = max(MIN_ENGINE_CASH, float(req.cash)) * _unit_scales(contract_multiplier, fractional)[1]
        bt = Backtest(
            df,
            wrapped,
            cash=engine_cash,
            # Raw fills — costs are charged to cash by `_cost_charged_strategy`.
            commission=0.0,
            # A Pine script's pyramiding holds several entries in one direction;
            # `_ContractSized._qw_admit_entry` then keeps TradingView's rule.
            exclusive_orders=int(req.pyramiding) <= 1,
            # margin=1.0 is not passed: a cash run is byte-identical to before.
            **({"margin": engine_margin} if engine_margin < 1.0 else {}),
        )
        stats = bt.run()
        start_bar = _indicator_start_bar(stats)
        tested = df
        if trade_from > 0:
            stats, tested = _window_stats(stats, df, trade_from)
        trades = stats.get("_trades")
        if trades is None or (isinstance(trades, pd.DataFrame) and trades.empty):
            trades = pd.DataFrame()
        # The dividends on the tested window's own bars, as the adapter indexes them.
        window_dividends = (
            {b - trade_from: a for b, a in dividend_bars.items() if b >= trade_from}
            if req.dividends is not None else None
        )
        result = _adapt_stats_to_backtest_result(
            stats, trades, tested, commission=0.0,
            entry_cost=entry_cost_frac, exit_cost=exit_cost_frac,
            exit_types=exit_types, entry_sls=entry_sls, entry_tps=entry_tps,
            cash=req.cash, multiplier=contract_multiplier, engine_cash=engine_cash,
            fractional=fractional, spread_per_fill=spread_per_fill, margin=engine_margin,
            dividends=window_dividends,
            **({"per_fill_usd": per_fill_usd} if per_fill_usd > 0 else {}),
            **({"borrow_fracs": borrow_fracs} if borrow_rate > 0 else {}),
            # On the tested window's bar index, as the trades are (`_window_stats`).
            stop_removals=[None if r is None else (r[0] - trade_from, r[1]) for r in stop_removals],
        )
        if window_dividends is not None:
            # The acknowledgement the app checks, as for `warmup`: the run is a
            # total return. Aggregates only, as fractions of the starting
            # account — never an amount per share or per date.
            received = sum(c for _b, c in dividend_ledger if c > 0)
            paid = sum(c for _b, c in dividend_ledger if c < 0)
            result["dividends"] = {
                "exDates": len(window_dividends),
                "held": len(dividend_ledger),
                "creditedPct": (received + paid) / engine_cash,
                "receivedPct": received / engine_cash,
                "paidPct": paid / engine_cash,
            }
        if borrow_rate > 0:
            # D181 P11: the acknowledgement the app checks, as for `dividends`. Aggregates only, the fee paid as a fraction
            # of the starting account, read off the trades the window reports.
            result["borrow"] = {
                "ratePerYear": borrow_rate,
                "shortTrades": sum(1 for t in result["trades"] if t.get("direction") == "short"),
                "paidPct": sum(paid for _f, paid in borrow_fracs) / engine_cash,
            }
        # Bars at the window's start before every `self.I` indicator had a
        # value: no signal could fire there, whatever the rules say.
        if start_bar is not None:
            result["indicatorWarmupBars"] = max(0, start_bar - trade_from)
        if trade_from > 0:
            # The acknowledgement the app checks: an engine that predates
            # `tradeFromIndex` ignores it and returns no `warmup`.
            result["warmup"] = {
                "bars": trade_from,
                "from": str(df.index[0]),
                "to": str(df.index[trade_from - 1]),
                "ordersBlocked": int(getattr(stats.get("_strategy"), "_qw_warmup_blocked", 0) or 0),
            }
        closed_flat = list(getattr(stats.get("_strategy"), "_qw_early_close_closed", []) or [])
        if req.flatOnEarlyClose:
            # The acknowledgement the app checks, as for `warmup`: the early
            # closes this engine held the rule on, and those it closed a position on.
            early_days = set(early_close_flat.values())
            result["earlyCloseFlat"] = {
                "sessions": sorted(early_days),
                "closed": [d for d in closed_flat if d in early_days],
            }
        if req.flatAtSessionEnd:
            # Every session it held the rule on, and those it closed a position on.
            result["sessionEndFlat"] = {
                "sessions": len(set(session_end_flat.values())),
                "closed": closed_flat,
            }
        return result

    try:
        # 120s, not 45s. MEASURED 2026-08-29 on five generations of one TJR
        # request, run strictly sequentially (no concurrency — the submissions
        # are timestamped one after the previous run's terminal artifact): the
        # two that completed took 42s and 41s against a 45s cap, and two more
        # blew through it. A 1-minute strategy over the standard 200,000-bar
        # budget does a per-bar Python loop; the cap was ~7% above the runs that
        # passed, so a 40% failure rate was the cap, not the strategies. The
        # child is still hard-killed, so a runaway is bounded — just at a limit
        # that fits the workload the product actually serves.
        # Since 2026-10-15 the 120s is CPU time, with a wall backstop under the
        # app's client budget (see _run_isolated).
        # Lane P stage 2 (5): passed only when the run requires the backstop, so every other run is called as before.
        result = _run_isolated(_do_run, seconds=_RUN_CPU_SECONDS, **({"require_seccomp": True} if req.requireSeccomp else {}))
    except _TimeoutError as e:
        return JSONResponse(status_code=504, content={"ok": False, "error": str(e)})
    except _EngineKilledError as e:
        return _engine_killed_response(e)
    except _EngineOverloadedError as e:
        return _engine_overloaded_response(e)
    except _SeccompFailedError as e:
        log.error("run refused: %s", e)
        return JSONResponse(status_code=503, content={"ok": False, "seccompFailed": True, "error": str(e)})
    except Exception as e:
        # Keep the frames that name the USER'S code, not just the tail.
        #
        # This was `[-5:]`, and a failure deep inside a library buries the user
        # frame beyond it. Measured 2026-08-30 on a generated SMT strategy: the
        # whole trace the repair round received was five lines of numpy
        # internals ending in "attempt to get argmax of an empty sequence" —
        # no file, no line, nothing in the strategy to point at. The same shape
        # as the 2026-08-28 KeyError that made repair guess and fail twice.
        tb = _select_trace_frames(traceback.format_exc().splitlines())
        log.exception("strategy execution failed")
        where = _where_in_strategy(req.code, _strategy_line(e))
        return JSONResponse(status_code=400, content={
            "ok": False,
            # Round 36 (P9): an exception with no message read "Strategy execution failed: " — name the type.
            "error": f"Strategy execution failed: {str(e) or type(e).__name__}{where}",
            "trace": _scrub_trace(tb),
            "seccompActive": _sandbox_armed(),
        })

    requested = int(((result.get("orderFills") or {}).get("requested")) or 0)
    if req.diagnoseZeroEntries and len(result["trades"]) == 0 and requested == 0:
        # No trade and no order: the entry conditions never all held. Say which
        # one stopped them, measured on these bars (entry_chain.py). A failure
        # here costs the explanation, never the run.
        try:
            # Its wall bound stays the 100 s it was: an explanation is never
            # worth holding the reply longer.
            # ROUND 96 (B2): counted on the account this run had — the code's
            # `self.equity` is these real dollars — so a size the code floors to
            # zero shares (`if shares >= 1:`) is the gate measured, not an order
            # reached on a $1,000,000 account the run never had.
            result["entryChain"] = _run_isolated(
                lambda: _diagnose_entries(req.code, df, discovered_params, req.params, cash=max(MIN_ENGINE_CASH, float(req.cash))),
                seconds=100, wall_seconds=100, **({"require_seccomp": True} if req.requireSeccomp else {}),
            )
        except Exception as e:  # noqa: BLE001
            log.warning("entry diagnosis failed: %s", e)

    # Round r103 (P5): the entry conditions at the bars asked, proved against the run above (entry_chain.py `trace_gates`).
    # The run again, with the class's `if` tests read and every wrapper as before; a failure here costs the explanation,
    # never the run. Not on a long run: it would be the same cost again, past the budget.
    window_bars = len(df) - trade_from
    asked = sorted({trade_from + int(i) for i in req.traceBars if 0 <= int(i) < window_bars})
    if asked and n_bars > TRACE_MAX_FRAME_BARS:
        result["gateTrace"] = {"version": _entry_chain.TRACE_VERSION, "withheld": "too many bars to run twice"}
    elif asked:
        def _prepare_traced(cls: type) -> None:
            if req.params:
                _apply_strategy_params(cls, discovered_params, req.params)

        try:
            result["gateTrace"] = _run_isolated(
                lambda: _entry_chain.trace_gates(
                    req.code, asked,
                    plain_trades=result["trades"], trade_from=trade_from,
                    run=_do_run,
                    compile_tree=_compile_strategy_tree, build_globals=_build_sandbox_globals,
                    extract_class=_extract_strategy_class, prepare_class=_prepare_traced,
                ),
                seconds=100, wall_seconds=100, **({"require_seccomp": True} if req.requireSeccomp else {}),
            )
        except Exception as e:  # noqa: BLE001
            log.warning("gate trace failed: %s", e)

    duration_ms = int((time.time() - started) * 1000)
    log.info("run done ip=%s bars=%d trades=%d dur=%dms code=%s",
             ip, n_bars, len(result["trades"]), duration_ms, body_hash)

    return JSONResponse(content={
        "ok": True,
        "result": result,
        "engine": "python",
        "durationMs": duration_ms,
        # Lane P stage 2 (5): whether this run ran under the syscall backstop (a run that required it and could not
        # have it did not get here).
        "seccompActive": _sandbox_armed(),
        "strategyParams": strategy_params_payload,
        # How costs were applied, stamped so a stored run can say which model
        # produced it: "cash" = debited from cash at each fill (engine v7+);
        # earlier runs folded the rate into the entry fill price.
        # `riskAnchor` says WHICH protective level initialRiskPct measures
        # against — round 53 changed it from the order's to the one in force on
        # the first bar the position was open. The lib stamps the engine version
        # from this, because lib and sidecar deploy separately.
        "costModel": {
            "charged": "cash",
            "entryFrac": entry_cost_frac,
            "exitFrac": exit_cost_frac,
            "riskAnchor": "in-force",
            # Engine v9 (round 81): a stop the fill bar of a limit/stop entry
            # certainly reached after the fill is booked on that bar; what the
            # bar cannot order is deferred and counted (`fillBarExits`).
            "fillBar": "checked",
            # Engine v12 (r108, L2): that check's second pass runs only exits, so
            # a stop-limit the library refused fills as the library alone fills it.
            "fillBarSecondPass": "exits-only",
            # Engine v10 (coverage audit v3, M-01): an entry queued on the last
            # bar stays pending; the pass after the data no longer fills it.
            "lastBarEntry": "pending",
            # A cost charged in PRICE per unit on each fill (a stated pip spread).
            "spreadPerFill": spread_per_fill,
            # Engine v11 (C5): dividends the request carries are credited in
            # cash on the ex-date to the position held into it.
            "dividends": "ex-date-cash",
            # Round 98 (P1): a flat fee in dollars on every fill — said only when the request sent one, so the app claims
            # it only when this engine charged it, and a request without one is answered byte for byte as before.
            **({"perFillUsd": per_fill_usd} if per_fill_usd > 0 else {}),
            # D181 P11: the borrow a short pays — said only when the request sent a rate, as `perFillUsd` is.
            **({"borrow": {"ratePerYear": borrow_rate, "charged": "shorts only, entry notional x rate x calendar days held / 365, at the close"}} if borrow_rate > 0 else {}),
        },
    })


# ─── /tick — live forward-test signal (P1) ─────────────────────────────────
#
# One step of the paper/forward-test loop. Given the recent lookback window
# (ending at the latest closed bar), replay the strategy and report the TARGET
# position it holds AT the last bar: a direction (long/short/flat) plus a signed
# target fraction of equity. The paper-loop worker sizes that against the live
# account's buying power and reconciles the live position toward the target.
#
# Why "target position" rather than an enter/exit edge: a target is idempotent —
# re-running the same bar yields the same desired state, so a retried tick can
# never double-act. It reuses the validated /run engine (same AST guard,
# RestrictedPython compile, sandbox, strategy extraction) rather than a separate
# streaming path. Limitation (documented): it is the end-of-lookback position
# from replaying the window, not a true incremental next() — close enough at bar
# cadence and far safer than a second, unvalidated execution path.
class TickRequest(BaseModel):
    code: str = Field(..., max_length=50_000)
    ohlcv: List[OhlcvBar] = Field(..., min_length=30, max_length=100_000)
    cash: float = 100_000.0
    commission: float = 0.001
    slippage: float = 0.0


class CompileRequest(BaseModel):
    code: str


@app.post("/compile", dependencies=[Depends(require_token)])
def compile_only(req: CompileRequest) -> JSONResponse:
    """
    Static validation only — the same AST guard and RestrictedPython pass /run
    performs, with no execution and no bars. Cheap (single-digit ms) and free of
    side effects.

    WHY: the orchestrator asks the trader to confirm the constants the model had
    to invent BEFORE running anything. Without this it was asking them to
    confirm parameters for code that could not compile — measured in production
    2026-08-29, where a generated NQ strategy used `self.trades_today += 1`
    (rejected: augmented assignment to an attribute) and the trader answered a
    question about a strategy that was already dead. Gate on this first.
    """
    try:
        _ast_safety_check(req.code)
    except SyntaxError as e:
        return JSONResponse(content={"ok": False, "error": f"Python syntax error: {e.msg}"})
    except ValueError as e:
        return JSONResponse(content={"ok": False, "error": str(e)})
    try:
        _compile_strategy(req.code)
    except SyntaxError as e:
        return JSONResponse(content={"ok": False, "error": f"Restricted compile failed: {e.msg}"})
    # Two setup events required on one bar, read from the source (entry_chain.py).
    return JSONResponse(content={"ok": True, "sameBar": _entry_chain.same_bar_events(req.code)})


def _diagnose_entries(code: str, df: pd.DataFrame, discovered: Dict[str, Union[int, float]],
                      overrides: Optional[Dict[str, Any]], cash: Optional[float] = None) -> Dict[str, Any]:
    """The code's entry path counted over `df`, orders stubbed (entry_chain.py),
    through the same restricted compile and namespace as /run."""
    def prepare(cls: type) -> None:
        if overrides:
            _apply_strategy_params(cls, discovered, overrides)

    return _entry_chain.diagnose(
        code, df,
        compile_tree=_compile_strategy_tree,
        build_globals=_build_sandbox_globals,
        extract_class=_extract_strategy_class,
        prepare_class=prepare,
        **({"cash": cash} if cash is not None else {}),
    )


class DiagnoseRequest(BaseModel):
    code: str = Field(..., max_length=50_000)
    ohlcv: List[OhlcvBar] = Field(..., min_length=50, max_length=250_000)
    params: Optional[Dict[str, Any]] = None


@app.post("/diagnose", dependencies=[Depends(require_token)])
def diagnose(req: DiagnoseRequest, http_req: Request) -> JSONResponse:
    """
    Before a run: the code over these bars with its orders stubbed and its `if`
    tests counted, plus the static same-bar check. Places no trade and reports
    no result — only whether, and where, the entry path stops (entry_chain.py).
    The params gate asks this of ICT code before the trader confirms, so a rule
    set that can place no order on these bars is said BEFORE the run, not after.
    """
    _rate_limit_check(http_req, "run", max_per_minute=60)
    try:
        _ast_safety_check(req.code)
        _compile_strategy(req.code)
    except (SyntaxError, ValueError) as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(e)})
    try:
        df = _ohlcv_to_dataframe(req.ohlcv)
    except BarOrderError as e:
        return _bar_order_refusal(e)
    req.ohlcv.clear()
    if NUMERIC_STACK_ERROR:
        raise HTTPException(status_code=503, detail=NUMERIC_STACK_ERROR)
    sandbox = _build_sandbox_globals()
    try:
        exec(_compile_strategy(req.code), sandbox)  # noqa: S102 — sandboxed
        cls_name = _extract_strategy_class(sandbox).__name__
    except Exception as e:  # noqa: BLE001
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Strategy module failed to load: {e}"})
    discovered = _discover_strategy_params(req.code, cls_name)
    try:
        chain = _run_isolated(lambda: _diagnose_entries(req.code, df, discovered, req.params), seconds=_RUN_CPU_SECONDS)
    except _TimeoutError as e:
        return JSONResponse(status_code=504, content={"ok": False, "error": str(e)})
    except _EngineKilledError as e:
        return _engine_killed_response(e)
    except _EngineOverloadedError as e:
        return _engine_overloaded_response(e)
    except Exception as e:  # noqa: BLE001
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Strategy execution failed: {str(e) or type(e).__name__}"})
    return JSONResponse(content={"ok": True, "sameBar": _entry_chain.same_bar_events(req.code), "entryChain": chain})


@app.post("/tick", dependencies=[Depends(require_token)])
def tick(req: TickRequest, http_req: Request) -> JSONResponse:
    _rate_limit_check(http_req, "tick", max_per_minute=60)

    # Layers 1-4: identical guard/compile/sandbox/extract as /run.
    try:
        _ast_safety_check(req.code)
    except SyntaxError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Python syntax error: {e.msg}"})
    except ValueError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(e)})
    try:
        compiled = _compile_strategy(req.code)
    except SyntaxError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Restricted compile failed: {e.msg}"})
    sandbox = _build_sandbox_globals()
    try:
        exec(compiled, sandbox)  # noqa: S102 — sandboxed via RestrictedPython + allowlist
    except ImportError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Sandbox import denied: {e}"})
    except Exception as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Strategy module failed to load: {e}"})
    try:
        StrategyCls = _extract_strategy_class(sandbox)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(e)})

    try:
        df = _ohlcv_to_dataframe(req.ohlcv)
    except BarOrderError as e:
        return _bar_order_refusal(e)
    if len(df) < 30:
        return JSONResponse(status_code=400, content={"ok": False, "error": "need at least 30 bars of lookback for a tick signal"})

    _commission = max(0.0, min(0.01, float(req.commission)))
    _slippage = max(0.0, min(0.005, float(req.slippage)))
    effective_commission = min(_commission + _slippage, 0.02)

    # backtesting.py force-closes any open position AFTER the final next(), so
    # reading position.size post-run is always 0. Two moves to read the true
    # target: (1) append one synthetic bar (a copy of the latest real bar) so a
    # market order placed on the latest REAL bar actually fills (fills land at
    # the next bar's open); (2) a thin subclass records position.size after each
    # next() — the value on the synthetic bar is the position resulting from the
    # latest real bar's decision, i.e. the target to reconcile the live account
    # toward.
    if isinstance(df.index, pd.DatetimeIndex) and len(df) >= 2:
        step = df.index[-1] - df.index[-2]
        syn = df.iloc[[-1]].copy()
        syn.index = [df.index[-1] + step]
        ext = pd.concat([df, syn])
    else:
        ext = pd.concat([df, df.iloc[[-1]]]).reset_index(drop=True)

    tracked = {"size": 0.0}

    # Same bracket guard the /run path applies. Without it, one order whose
    # stop/target sits on the wrong side of its entry raises ValueError out of
    # the broker and takes the whole tick with it — and /tick drives the PAPER
    # loop, so a strategy that backtested cleanly could still break forward
    # testing on the first bar that produced a degenerate level.
    _GuardedForTick = _fill_anchored_strategy(_bracket_guard_strategy(_oco_entry_strategy(StrategyCls)))

    class _Tracked(_GuardedForTick):  # type: ignore[valid-type, misc]
        def next(self):  # noqa: D401
            super().next()
            try:
                tracked["size"] = float(self.position.size)
            except Exception:
                pass

    def _do_tick() -> pd.Series:
        bt = Backtest(
            ext,
            _Tracked,
            cash=max(MIN_ENGINE_CASH, float(req.cash)),
            commission=effective_commission,
            exclusive_orders=True,
        )
        return bt.run()

    try:
        stats = _run_with_timeout(_do_tick, seconds=15)
    except _TimeoutError as e:
        return JSONResponse(status_code=504, content={"ok": False, "error": str(e)})
    except Exception as e:
        tb = traceback.format_exc().splitlines()[-5:]
        return JSONResponse(status_code=400, content={"ok": False, # Round 36 (P9): an exception with no message read "Strategy execution failed: " — name the type.
            "error": f"Strategy execution failed: {str(e) or type(e).__name__}", "trace": _scrub_trace(tb)})

    last_close = _safe_float(df["Close"].iloc[-1])
    equity_final = _safe_float(stats.get("Equity Final [$]")) or max(MIN_ENGINE_CASH, float(req.cash))
    size = _safe_float(tracked["size"])
    target_fraction = 0.0
    if equity_final > 0 and last_close > 0:
        target_fraction = max(-1.0, min(1.0, (size * last_close) / equity_final))
    signal = "long" if size > 0 else "short" if size < 0 else "flat"
    last_date = req.ohlcv[-1].date if req.ohlcv else None

    return JSONResponse(content={
        "ok": True,
        "signal": signal,
        "targetFraction": target_fraction,
        "lastClose": last_close,
        "lastDate": last_date,
        "engine": "python",
    })


# ─── Notebook kernel (RE-1) ────────────────────────────────────────────────
#
# A long-lived per-session Python namespace for /research notebook cells.
# Lighter sandbox than the strategy-runner endpoint above:
#
#   * Same RestrictedPython compile pass + import allowlist
#   * AST guard relaxed to allow any statement at top level (notebook cells
#     are by nature sequences of assignments, function defs, control flow)
#   * stdout captured per cell — `print(df.head())` works as expected
#   * Bare last expression auto-assigned to qwLastResult so its repr can be
#     surfaced as the cell's "result"
#   * DataFrame previews auto-emitted from any pd.DataFrame in the namespace
#
# Session state lives in-process (dict keyed by sessionId). 30-minute TTL,
# evicted lazily on each request. Single-process is fine for v1; a future
# scale-out pass can move the state into Redis or a Postgres LISTEN/NOTIFY
# pubsub.
import contextlib
import io as _io
from datetime import datetime, timezone

NOTEBOOK_SESSION_TTL_SEC = 30 * 60
NOTEBOOK_MAX_CELL_BYTES = 256 * 1024  # 256 KB per cell — generous, not unbounded
NOTEBOOK_CELL_TIMEOUT_SEC = 30
NOTEBOOK_DF_PREVIEW_ROWS = 10
NOTEBOOK_STDOUT_MAX_BYTES = 64 * 1024


_kernel_sessions: Dict[str, Dict[str, Any]] = {}


def _evict_expired_sessions() -> None:
    """Drop session entries whose lastUsed is older than NOTEBOOK_SESSION_TTL_SEC."""
    now = time.time()
    expired = [sid for sid, sess in _kernel_sessions.items() if now - sess.get("lastUsed", now) > NOTEBOOK_SESSION_TTL_SEC]
    for sid in expired:
        _kernel_sessions.pop(sid, None)


def _notebook_ast_check(code: str) -> None:
    """
    Lighter AST guard for notebook cells. Same forbidden-name + dunder rules
    as `_ast_safety_check`, but any top-level statement type is permitted —
    notebook cells routinely contain assignments, control flow, function
    definitions, etc.
    """
    tree = ast.parse(code)
    forbidden_names = _FORBIDDEN_SANDBOX_NAMES
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden_names:
            raise ValueError(f"use of '{node.id}' is not permitted in the sandbox")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            if node.attr not in {"__init__", "__class__"}:
                raise ValueError(f"dunder attribute access '{node.attr}' is not permitted")
        # Same I/O + eval sink block as `_ast_safety_check` — pandas/numpy file /
        # network / deserialize methods must not be reachable from kernel cells
        # or trade-analysis code either (parity so the gates can't drift apart).
        if isinstance(node, ast.Attribute) and _forbidden_io_attr(node.attr):
            raise ValueError(f"method '{node.attr}' is not permitted in the sandbox")


def _analysis_ast_check(code: str) -> None:
    """
    Parse-time guard for the trade-analysis path. Strictly STRONGER than the
    notebook gate: it keeps the relaxed notebook rules (any top-level statement —
    analysis code needs assignments, control flow, helper defs) AND adds the
    strategy path's import allowlist so a non-allowlisted `import os` is rejected
    at parse time, not only by the runtime guarded-import hook. Defense-in-depth
    for code generated to run over the user's own uploaded trades.
    """
    _notebook_ast_check(code)
    tree = ast.parse(code)
    # The shared forbidden-name + dunder rules (now including getattr/setattr/
    # delattr/vars via _notebook_ast_check) already close the string-indirection
    # escape. On top of that, add the strategy path's import allowlist so a
    # non-allowlisted `import os` is rejected at parse time, not only by the
    # runtime guarded-import hook.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _assert_import_allowed(alias.name)
        elif isinstance(node, ast.ImportFrom):
            _assert_import_allowed(node.module)


def _split_last_expression(code: str) -> Tuple[str, bool]:
    """
    If the cell's last top-level statement is a bare expression, rewrite it
    to `qwLastResult = <expr>` so the repr can be surfaced. Returns
    (rewritten_source, captured) where captured indicates whether the cell
    has a result expression.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, False
    if not tree.body:
        return code, False
    last = tree.body[-1]
    if not isinstance(last, ast.Expr):
        return code, False
    # Rebuild source: lines 1..(last.lineno-1) verbatim, then the rewrite.
    src_lines = code.splitlines(keepends=True)
    head = "".join(src_lines[: last.lineno - 1])
    last_expr_src = ast.unparse(last.value)  # py 3.9+
    rewritten = f"{head}qwLastResult = ({last_expr_src})\n"
    return rewritten, True


def _json_safe(v: Any) -> Any:
    """
    Convert a single dataframe cell to something json.dumps will accept.
    Pandas NaN, +/- Inf, and arbitrary objects all need careful handling
    or the JSON encoder raises ValueError.
    """
    if v is None:
        return None
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(v, (int, str, bool)):
        return v
    return repr(v)


def _json_safe_deep(v: Any, _depth: int = 0) -> Any:
    """Recursively coerce an analysis `result` (nested dict/list/np/pd) into a
    JSON-serializable shape. Bounded depth + width so a pathological result
    can't blow up the response."""
    if _depth > 6:
        return repr(v)[:512]
    if isinstance(v, dict):
        return {str(k): _json_safe_deep(val, _depth + 1) for k, val in list(v.items())[:200]}
    if isinstance(v, (list, tuple)):
        return [_json_safe_deep(x, _depth + 1) for x in list(v)[:5000]]
    if isinstance(v, np.ndarray):
        return _json_safe_deep(v.tolist(), _depth + 1)
    if isinstance(v, pd.Series):
        return _json_safe_deep(v.tolist(), _depth + 1)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return _json_safe(float(v))
    return _json_safe(v)


def _df_previews(ns: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Find any pandas.DataFrame referenced by user-defined names in the
    session globals and emit a small preview for each. Limit to the 5
    most-recently-touched names so a notebook with hundreds of variables
    doesn't blow up the response size.
    """
    out: List[Dict[str, Any]] = []
    for name, val in ns.items():
        if name.startswith("__") or name.startswith("_qw"):
            continue
        if isinstance(val, pd.DataFrame):
            try:
                head = val.head(NOTEBOOK_DF_PREVIEW_ROWS).to_dict(orient="records")
                head = [{k: _json_safe(v) for k, v in row.items()} for row in head]
                out.append({
                    "name": name,
                    "shape": [int(val.shape[0]), int(val.shape[1])],
                    "columns": [str(c) for c in val.columns][:30],
                    "head": head,
                })
                if len(out) >= 5:
                    break
            except Exception:
                # If a DataFrame can't be previewed, skip it rather than 500.
                continue
    return out


class KernelExecRequest(BaseModel):
    sessionId: str = Field(..., min_length=1, max_length=128)
    code: str = Field(..., max_length=NOTEBOOK_MAX_CELL_BYTES)


class KernelResetRequest(BaseModel):
    sessionId: str = Field(..., min_length=1, max_length=128)


@app.post("/kernel/exec", dependencies=[Depends(require_kernel_enabled), Depends(require_token)])
def kernel_exec(req: KernelExecRequest, http_req: Request) -> JSONResponse:
    # Notebook cells are lighter than /run but still execute user code in a
    # persistent kernel — cap per IP to prevent unbounded loop abuse.
    _rate_limit_check(http_req, "kernel-exec", max_per_minute=30)
    started = time.time()
    ip = http_req.headers.get("x-forwarded-for", http_req.client.host if http_req.client else "-")
    _evict_expired_sessions()

    # ── Get / create session namespace ────────────────────────────────────
    sess = _kernel_sessions.get(req.sessionId)
    if sess is None:
        sess = {
            "globals": _build_sandbox_globals(),  # reuse the same allowlist
            "lastUsed": time.time(),
            "createdAt": datetime.now(timezone.utc).isoformat(),
        }
        _kernel_sessions[req.sessionId] = sess
    sess["lastUsed"] = time.time()
    ns: Dict[str, Any] = sess["globals"]

    # ── AST check (notebook variant — top-level statements OK) ────────────
    try:
        _notebook_ast_check(req.code)
    except SyntaxError as e:
        return JSONResponse(status_code=200, content={"ok": False, "error": f"Python syntax error: {e.msg}", "stdout": "", "result_repr": None, "dataframes": []})
    except ValueError as e:
        return JSONResponse(status_code=200, content={"ok": False, "error": str(e), "stdout": "", "result_repr": None, "dataframes": []})

    # ── Last-expression rewrite + RestrictedPython compile ────────────────
    rewritten, captured = _split_last_expression(req.code)
    try:
        compiled = compile_restricted(rewritten, filename="<notebook_cell>", mode="exec")
    except SyntaxError as e:
        return JSONResponse(status_code=200, content={"ok": False, "error": f"Restricted compile failed: {e.msg}", "stdout": "", "result_repr": None, "dataframes": []})

    # ── Exec with stdout capture + wall-clock timeout ─────────────────────
    buf = _io.StringIO()
    err_msg: Optional[str] = None

    def _do_exec() -> None:
        nonlocal err_msg
        try:
            with contextlib.redirect_stdout(buf):
                exec(compiled, ns)  # noqa: S102 — sandboxed
        except ImportError as ie:
            err_msg = f"Sandbox import denied: {ie}"
        except Exception as ex:
            err_msg = f"{type(ex).__name__}: {ex}"

    try:
        _run_with_timeout(_do_exec, seconds=NOTEBOOK_CELL_TIMEOUT_SEC)
    except _TimeoutError as e:
        return JSONResponse(status_code=200, content={"ok": False, "error": str(e), "stdout": buf.getvalue()[-NOTEBOOK_STDOUT_MAX_BYTES:], "result_repr": None, "dataframes": []})

    # Gather result_repr from qwLastResult if we rewrote a bare expression
    result_repr: Optional[str] = None
    if captured and "qwLastResult" in ns:
        try:
            val = ns.pop("qwLastResult")
            if val is not None:
                result_repr = repr(val)
                if len(result_repr) > 8 * 1024:
                    result_repr = result_repr[:8 * 1024] + "… [truncated]"
        except Exception:
            result_repr = None

    stdout = buf.getvalue()
    if len(stdout) > NOTEBOOK_STDOUT_MAX_BYTES:
        stdout = stdout[:NOTEBOOK_STDOUT_MAX_BYTES] + "\n… [stdout truncated]\n"

    duration_ms = int((time.time() - started) * 1000)
    log.info("kernel exec sid=%s bytes=%d dur=%dms ok=%s ip=%s",
             req.sessionId[:8], len(req.code), duration_ms, err_msg is None, ip)

    return JSONResponse(content={
        "ok": err_msg is None,
        "error": err_msg,
        "stdout": stdout,
        "result_repr": result_repr,
        "dataframes": _df_previews(ns),
        "durationMs": duration_ms,
    })


@app.post("/kernel/reset", dependencies=[Depends(require_kernel_enabled), Depends(require_token)])
def kernel_reset(req: KernelResetRequest) -> JSONResponse:
    _kernel_sessions.pop(req.sessionId, None)
    return JSONResponse(content={"ok": True})


# ─── Trade-log analysis ─────────────────────────────────────────────────────
ANALYZE_MAX_TRADES = 50000


class AnalyzeRequest(BaseModel):
    """A user's trade log + generated pandas analysis code. The code runs in a
    ONE-SHOT sandbox (no persistent session) with the trades injected as a
    `trades` DataFrame, behind the same RestrictedPython gate + allowlist as the
    strategy/notebook paths. The code should set `result = {...}` (JSON-safe)
    and/or end in a bare expression."""
    trades: List[Dict[str, Any]] = Field(default_factory=list)
    code: str = Field(..., max_length=NOTEBOOK_MAX_CELL_BYTES)


@app.post("/analyze", dependencies=[Depends(require_token)])
def analyze(req: AnalyzeRequest, http_req: Request) -> JSONResponse:
    _rate_limit_check(http_req, "analyze", max_per_minute=30)
    started = time.time()

    def _fail(msg: str) -> JSONResponse:
        return JSONResponse(status_code=200, content={
            "ok": False, "error": msg, "result": None, "result_repr": None,
            "stdout": "", "dataframes": [],
        })

    if len(req.trades) > ANALYZE_MAX_TRADES:
        return _fail(f"too many trades ({len(req.trades)} > {ANALYZE_MAX_TRADES})")

    # ── Parse-time guard (notebook rules + import allowlist) ──────────────────
    try:
        _analysis_ast_check(req.code)
    except SyntaxError as e:
        return _fail(f"Python syntax error: {e.msg}")
    except ValueError as e:
        return _fail(str(e))

    rewritten, captured = _split_last_expression(req.code)
    try:
        compiled = compile_restricted(rewritten, filename="<analysis>", mode="exec")
    except SyntaxError as e:
        return _fail(f"Restricted compile failed: {e.msg}")

    # ── One-shot namespace with the trades injected as data ───────────────────
    ns = _build_sandbox_globals()
    try:
        ns["trades"] = pd.DataFrame(req.trades)
    except Exception as e:  # malformed rows
        return _fail(f"could not build trades DataFrame: {type(e).__name__}: {e}")

    buf = _io.StringIO()
    err_msg: Optional[str] = None

    def _do_exec() -> None:
        nonlocal err_msg
        try:
            with contextlib.redirect_stdout(buf):
                exec(compiled, ns)  # noqa: S102 — sandboxed
        except ImportError as ie:
            err_msg = f"Sandbox import denied: {ie}"
        except Exception as ex:
            err_msg = f"{type(ex).__name__}: {ex}"

    try:
        _run_with_timeout(_do_exec, seconds=NOTEBOOK_CELL_TIMEOUT_SEC)
    except _TimeoutError as e:
        return _fail(str(e))

    if err_msg is not None:
        return JSONResponse(status_code=200, content={
            "ok": False, "error": err_msg,
            "result": None, "result_repr": None,
            "stdout": buf.getvalue()[-NOTEBOOK_STDOUT_MAX_BYTES:], "dataframes": [],
        })

    result = _json_safe_deep(ns.get("result")) if "result" in ns else None
    result_repr: Optional[str] = None
    if captured and "qwLastResult" in ns:
        try:
            val = ns.pop("qwLastResult")
            if val is not None:
                result_repr = repr(val)[:8 * 1024]
        except Exception:
            result_repr = None

    stdout = buf.getvalue()
    if len(stdout) > NOTEBOOK_STDOUT_MAX_BYTES:
        stdout = stdout[:NOTEBOOK_STDOUT_MAX_BYTES] + "\n… [stdout truncated]\n"

    return JSONResponse(content={
        "ok": True, "error": None,
        "result": result, "result_repr": result_repr,
        "stdout": stdout, "dataframes": _df_previews(ns),
        "durationMs": int((time.time() - started) * 1000),
    })


# ─── /portfolio — one account across several symbols (portfolio.py) ────────
#
# The strategy is a function, `weights(history, date) -> {symbol: weight}`,
# compiled under exactly the policy /run uses (`_ast_safety_check`, the
# RestrictedPython compile, `_build_sandbox_globals`) and run in the same
# isolated child. Only the shape differs: a top-level function instead of a
# Strategy class, and the engine in portfolio.py instead of backtesting.py.
_PORTFOLIO_SYMBOL = r"^[A-Z0-9][A-Z0-9.\-=^/]{0,19}$"


class PortfolioCost(BaseModel):
    # The product's convention (lib/defaultCosts.ts): commission per ROUND
    # TRIP, slippage per SIDE, each a fraction of notional.
    commission: float = Field(0.0, ge=0.0, le=0.05)
    slippage: float = Field(0.0, ge=0.0, le=0.02)
    # D181 P11: the stock-borrow fee a short in this symbol pays, a fraction of notional a year. Read only on a request
    # that allows shorts (`allowShort`); see portfolio.py.
    borrow: float = Field(0.0, ge=0.0, le=5.0)


class PortfolioDividend(BaseModel):
    # A cash dividend per share on its ex-date (YYYY-MM-DD), in the bars' own
    # price units: the lib scales the vendor's figure like that session's
    # prices (lib/tiingo.ts withDividendRecord), as for /run's `dividends`.
    date: str = Field(..., max_length=40)
    amount: float = Field(..., gt=0)

    @model_validator(mode="after")
    def _finite(self) -> "PortfolioDividend":
        if not math.isfinite(self.amount):
            raise ValueError("a dividend amount must be finite")
        return self


class PortfolioRequest(BaseModel):
    code: str = Field(..., max_length=50_000)
    # Daily bars per symbol. 20,000 a symbol is ~80 years of sessions; ten of
    # them stay far under /run's 250,000-bar ceiling.
    bars: Dict[str, List[OhlcvBar]]
    # First date of the tested window; bars before it are history the strategy
    # may read (its warm-up), never traded or measured.
    tradeFrom: Optional[str] = None
    rebalance: str = "monthly"
    cash: float = Field(100_000.0, gt=0)
    costs: Dict[str, PortfolioCost] = Field(default_factory=dict)
    probe: bool = True
    # Cash dividends per symbol (engine v2, 2026-10-12): sent, an empty list for
    # a symbol that paid none, only when EVERY symbol's bars carried the data
    # vendor's dividend record. Absent, the run is a price return, as before.
    # See portfolio.py.
    dividends: Optional[Dict[str, List[PortfolioDividend]]] = None
    # D181 P11 (beta.multi_symbol): a negative weight is a short, the gross exposure is capped at 1 and each short pays
    # its symbol's `borrow`. False — the default, and every request that does not send it — refuses a negative weight,
    # and the response is byte for byte as before. See portfolio.py.
    allowShort: bool = False

    @model_validator(mode="after")
    def _check_symbols(self) -> "PortfolioRequest":
        import re
        n = len(self.bars)
        if n < _portfolio.MIN_SYMBOLS or n > _portfolio.MAX_SYMBOLS:
            raise ValueError(f"a portfolio holds {_portfolio.MIN_SYMBOLS} to {_portfolio.MAX_SYMBOLS} symbols (got {n})")
        for sym, rows in self.bars.items():
            if not re.match(_PORTFOLIO_SYMBOL, sym):
                raise ValueError(f"not a symbol: {sym!r}")
            if not (2 <= len(rows) <= 20_000):
                raise ValueError(f"{sym}: between 2 and 20,000 daily bars per symbol (got {len(rows)})")
        if self.rebalance not in _portfolio.REBALANCE_FREQUENCIES:
            raise ValueError(f"rebalance must be one of {', '.join(_portfolio.REBALANCE_FREQUENCIES)}")
        for sym, items in (self.dividends or {}).items():
            if sym not in self.bars:
                raise ValueError(f"dividends for {sym!r}, which has no bars in this request")
            if len(items) > 5000:
                raise ValueError(f"{sym}: at most 5,000 dividends per symbol (got {len(items)})")
        return self


def _extract_weights_function(ns: Dict[str, Any]) -> Any:
    fn = ns.get("weights")
    if not isinstance(fn, types.FunctionType):
        raise ValueError("a portfolio strategy defines one top-level function: def weights(history, date) -> dict")
    return fn


@app.post("/portfolio", dependencies=[Depends(require_token)])
def portfolio_run(req: PortfolioRequest, http_req: Request) -> JSONResponse:
    _rate_limit_check(http_req, "portfolio", max_per_minute=60)
    started = time.time()
    try:
        _ast_safety_check(req.code)
    except SyntaxError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Python syntax error: {e.msg}"})
    except ValueError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(e)})
    try:
        compiled = _compile_strategy(req.code, filename="<user_portfolio>")
    except SyntaxError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Restricted compile failed: {e.msg}"})

    def make_weights_fn() -> Any:
        # A fresh namespace for every pass of the engine (the probe re-runs it),
        # so no state the code keeps survives from one pass into the next.
        sandbox = _build_sandbox_globals()
        exec(compiled, sandbox)  # noqa: S102 — sandboxed via RestrictedPython + allowlist
        return _extract_weights_function(sandbox)

    try:
        make_weights_fn()
    except ImportError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Sandbox import denied: {e}"})
    except ValueError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(e)})
    except Exception as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Strategy module failed to load: {e}"})
    if NUMERIC_STACK_ERROR:
        raise HTTPException(status_code=503, detail=NUMERIC_STACK_ERROR)

    try:
        frames = {sym: _portfolio.frame_from_bars([b.model_dump() for b in rows]) for sym, rows in req.bars.items()}
    except _portfolio.PortfolioError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(e)})
    req.bars.clear()
    # Without shorts allowed the borrow field is not passed on, so the engine reads exactly what it read before.
    costs = {sym: c.model_dump(exclude=None if req.allowShort else {"borrow"}) for sym, c in req.costs.items()}
    dividends = (
        {sym: [d.model_dump() for d in items] for sym, items in req.dividends.items()}
        if req.dividends is not None else None
    )

    def _do_run() -> Dict[str, Any]:
        return _portfolio.run_portfolio(
            frames, make_weights_fn,
            trade_from=req.tradeFrom, rebalance=req.rebalance, costs=costs, cash=float(req.cash), probe=req.probe,
            dividends=dividends,
            **({"allow_short": True} if req.allowShort else {}),
        )

    try:
        result = _run_isolated(_do_run, seconds=_RUN_CPU_SECONDS)
    except _TimeoutError as e:
        return JSONResponse(status_code=504, content={"ok": False, "error": str(e)})
    except _EngineKilledError as e:
        return _engine_killed_response(e)
    except _EngineOverloadedError as e:
        return _engine_overloaded_response(e)
    except Exception as e:
        log.exception("portfolio execution failed")
        message = str(e) or type(e).__name__
        # Raised in the forked child, a PortfolioError crosses as "PortfolioError: …".
        message = message.split("PortfolioError: ", 1)[-1]
        return JSONResponse(status_code=400, content={"ok": False, "error": f"Strategy execution failed: {message}"})

    return JSONResponse(content={
        "ok": True,
        "result": result,
        "engine": "portfolio",
        "engineVersion": _portfolio.ENGINE_VERSION,
        "durationMs": int((time.time() - started) * 1000),
        "costModel": {
            "charged": "per traded dollar",
            "perSide": "half the round-trip commission plus one side of slippage, on every buy and every sell",
            "fills": "next bar open",
            # Engine v2: dividends the request carries are credited in cash at
            # the start of each ex-date bar (portfolio.py).
            **({"dividends": "ex-date-cash"} if dividends is not None else {}),
            # D181 P11: said only when the request allowed shorts, so the app claims the borrow only when it was charged.
            **({"shorts": "allowed", "borrow": "shorts only, fill notional x rate x calendar days held / 365, accrued each bar"} if req.allowShort else {}),
        },
    })


@app.exception_handler(Exception)
def unhandled(_req: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled: %s", exc)
    return JSONResponse(status_code=500, content={"ok": False, "error": "internal error"})
