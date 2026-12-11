"""
Why a strategy takes no trade — measured, and the one shape decidable from the
source. Sidecar-internal: not in ALLOWED_MODULES, so strategy code cannot
import it.

2026-10-12 (docs/ICT-SEQUENCE-GENERATION-2026-10-12.md). Three stored TJR
generations failed in three different ways, and the cards said nothing true
about any of them: a 0-trade card blamed "the gap on the break bar" off a
regex that matched an OR; another said only "the rule never fired". Replaying
each code with its `if` conditions counted settled every case in one line:

  * round 92 P4: 13 bars reached the order check; on the 3 where everything
    before it held, `np.isfinite(stop)` was false (the stop's "second swing"
    was reset every morning);
  * the research TJR v2: 2 bars reached the order check; `target > price` was
    false on both (the target was the swing the trigger had just broken).

Two things live here:

``same_bar_events(code)`` — static. A condition in ``next()`` that requires
two different kinds of setup EVENT from the ``qw_features.ict`` helpers (a
sweep, a structure break, a gap, an order block, a retrace into one, a swing)
on the SAME bar: in one ``and`` chain, in nested ``if``s, or behind an early
``return`` guard. Steps of a setup happen in sequence, so requiring two of them
on one bar is the shape that empties a run (the gap-on-the-break-bar study:
0 trades where siblings took 5-53). An ``or`` is not a requirement and is never
reported. Only reads of a helper's event column at ``[-1]`` count — a state
variable, a window scan (``[-k]``) or a raw-price comparison is not an event
this reader can name, so it says nothing about them.

``diagnose(...)`` — measured. Every ``if`` test in the strategy's methods
(``init`` excepted) is wrapped so each evaluation and each ``and``/``or``
operand's truth is counted, ``buy``/``sell`` are stubbed so the position stays
flat (a zero-order run's own state, bar for bar), and the class runs once over
the bars. The result names the condition that stopped the entry path furthest
along, the operand that failed there, and how many bars got that far.
"""
from __future__ import annotations

import ast
import copy
import io
import math
import re
import tokenize
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from backtesting import Backtest

from qw_features import ict as _ict

# The helpers' EVENT columns: True on the bar something happens. States
# (`fvg_active`, `trend`) and levels are not events and are not listed.
EVENT_COLUMNS: Dict[str, Dict[str, str]] = {
    "fair_value_gaps": {"bull": "gap", "bear": "gap", "entered_bull": "retrace", "entered_bear": "retrace"},
    "order_blocks": {"bull": "order block", "bear": "order block", "entered_bull": "retrace", "entered_bear": "retrace"},
    "liquidity_sweeps": {"swept_high": "sweep", "swept_low": "sweep"},
    "market_structure": {
        "close_above_swing_high": "structure break", "close_below_swing_low": "structure break",
        "bos_up": "structure break", "bos_down": "structure break",
        "mss_up": "structure break", "mss_down": "structure break",
    },
    "swing_points": {"is_swing_high": "swing", "is_swing_low": "swing"},
}

Event = Tuple[str, str]  # (family, column)


# ─── shared AST helpers ───────────────────────────────────────────────────

def _strategy_class(tree: ast.Module) -> Optional[ast.ClassDef]:
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            return node
    return None


def _method(cls: ast.ClassDef, name: str) -> Optional[ast.FunctionDef]:
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _call_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Call):
        f = node.func
        if isinstance(f, ast.Name):
            return f.id
        if isinstance(f, ast.Attribute):
            return f.attr
    return None


def _self_attr(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return node.attr
    return None


def _is_minus_one(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant) and node.operand.value == 1
    ) or (isinstance(node, ast.Constant) and node.value == -1)


# ─── static: two sequential events required on one bar ────────────────────

class _EventFlow:
    """Which names, dict keys and `self.` attributes carry a helper event."""

    def __init__(self) -> None:
        self.frames: Dict[str, str] = {}      # variable -> helper name
        self.names: Dict[str, Event] = {}     # variable -> event it carries
        self.keys: Dict[str, Event] = {}      # dict/column key -> event
        self.attrs: Dict[str, Event] = {}     # self.<attr> -> event

    def helper_of(self, value: ast.AST) -> Optional[str]:
        name = _call_name(value)
        if name in EVENT_COLUMNS:
            return name
        if name == "htf_feature" and isinstance(value, ast.Call) and len(value.args) >= 3:
            fn = value.args[2]
            inner = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
            if inner in EVENT_COLUMNS:
                return inner
        return None

    def event_in(self, expr: ast.AST) -> Optional[Event]:
        for node in ast.walk(expr):
            if isinstance(node, ast.Subscript):
                key = node.slice
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    base = node.value
                    if isinstance(base, ast.Name) and base.id in self.frames:
                        fam = EVENT_COLUMNS[self.frames[base.id]].get(key.value)
                        if fam:
                            return (fam, key.value)
                    if key.value in self.keys:
                        return self.keys[key.value]
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in self.names:
                return self.names[node.id]
        return None

    def learn(self, cls: ast.ClassDef) -> None:
        # Two passes so a name defined after its first textual use still flows.
        for _ in range(2):
            for node in ast.walk(cls):
                if isinstance(node, ast.Dict):
                    for k, v in zip(node.keys, node.values):
                        if isinstance(k, ast.Constant) and isinstance(k.value, str) and v is not None:
                            ev = self.event_in(v)
                            if ev:
                                self.keys[k.value] = ev
                if not isinstance(node, ast.Assign):
                    continue
                helper = self.helper_of(node.value)
                ev = None if helper else self.event_in(node.value)
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        if helper:
                            self.frames[tgt.id] = helper
                        elif ev:
                            self.names[tgt.id] = ev
                    attr = _self_attr(tgt)
                    if attr and ev:
                        self.attrs[attr] = ev
                    if (isinstance(tgt, ast.Subscript) and isinstance(tgt.slice, ast.Constant)
                            and isinstance(tgt.slice.value, str) and ev):
                        self.keys[tgt.slice.value] = ev


def _direct_read(node: ast.AST, flow: _EventFlow, local: Dict[str, Tuple[str, Event]]) -> Optional[Tuple[str, Event]]:
    """`self.X[-1]` (alone, compared, or in bool()) for an event attribute X,
    or a local name assigned from one in this method."""
    if isinstance(node, ast.Compare) and len(node.comparators) == 1:
        # `self.X[-1] > 0.5`, `self.X[-1] == 1`, `0.5 < self.X[-1]` — the event is
        # required True. `self.X[-1] < 0.5` / `== 0` requires it False: not a read.
        op = node.ops[0]
        left, right = node.left, node.comparators[0]
        if isinstance(op, (ast.Gt, ast.GtE, ast.Eq)) and isinstance(right, ast.Constant):
            got = _direct_read(left, flow, local)
            if got and not (isinstance(op, ast.Eq) and right.value in (0, False)):
                return got
        if isinstance(op, (ast.Lt, ast.LtE)) and isinstance(left, ast.Constant):
            return _direct_read(right, flow, local)
        return None
    if isinstance(node, ast.Call) and _call_name(node) == "bool" and len(node.args) == 1:
        return _direct_read(node.args[0], flow, local)
    if isinstance(node, ast.Subscript) and _is_minus_one(node.slice):
        attr = _self_attr(node.value)
        if attr and attr in flow.attrs:
            return (f"self.{attr}[-1]", flow.attrs[attr])
    if isinstance(node, ast.Name) and node.id in local:
        return local[node.id]
    return None


def _negated_read(node: ast.AST, flow: _EventFlow, local: Dict[str, Tuple[str, Event]]) -> Optional[Tuple[str, Event]]:
    """The read a guard `if <this>: return` makes REQUIRED after it."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _direct_read(node.operand, flow, local)
    if isinstance(node, ast.Compare) and len(node.comparators) == 1:
        op, right = node.ops[0], node.comparators[0]
        if isinstance(op, (ast.Lt, ast.LtE)) and isinstance(right, ast.Constant):
            return _direct_read(node.left, flow, local)
        if isinstance(op, ast.Eq) and isinstance(right, ast.Constant) and right.value in (0, False):
            return _direct_read(node.left, flow, local)
    return None


def _required_reads(test: ast.AST, flow: _EventFlow, local: Dict[str, Tuple[str, Event]]) -> List[Tuple[str, Event]]:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        out: List[Tuple[str, Event]] = []
        for v in test.values:
            out.extend(_required_reads(v, flow, local))
        return out
    got = _direct_read(test, flow, local)
    return [got] if got else []


def _ends_in_exit(body: List[ast.stmt]) -> bool:
    return bool(body) and isinstance(body[-1], (ast.Return, ast.Continue))


def same_bar_events(code: str) -> List[Dict[str, Any]]:
    """Conditions in `next()` that require two kinds of setup event on one bar."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    cls = _strategy_class(tree)
    nxt = _method(cls, "next") if cls else None
    if nxt is None:
        return []
    flow = _EventFlow()
    flow.learn(cls)
    if not flow.attrs and not flow.names and not flow.keys:
        return []
    lines = code.splitlines()
    findings: List[Dict[str, Any]] = []
    seen: set = set()

    def report(line: int, reads: List[Tuple[str, Event]]) -> None:
        fams: Dict[str, str] = {}
        for text, (fam, _col) in reads:
            fams.setdefault(fam, text)
        if len(fams) < 2 or line in seen:
            return
        seen.add(line)
        findings.append({
            "line": line,
            "code": lines[line - 1].strip() if 0 < line <= len(lines) else "",
            "events": [{"read": t, "kind": f} for f, t in fams.items()],
        })

    def walk(body: List[ast.stmt], held: List[Tuple[str, Event]], local: Dict[str, Tuple[str, Event]]) -> None:
        held = list(held)
        for stmt in body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                got = _direct_read(stmt.value, flow, local)
                if got:
                    local = {**local, stmt.targets[0].id: got}
                else:
                    reads = _required_reads(stmt.value, flow, local)
                    if isinstance(stmt.value, ast.BoolOp) and len(reads) >= 2:
                        report(stmt.lineno, reads)
            if isinstance(stmt, ast.If):
                reads = _required_reads(stmt.test, flow, local)
                if reads and len({f for _t, (f, _c) in held}) < 2:
                    # Reported where the second kind of event joins, once —
                    # not again on every `if` nested inside it.
                    report(stmt.lineno, held + reads)
                walk(stmt.body, held + reads, local)
                walk(stmt.orelse, held, local)
                if _ends_in_exit(stmt.body) and not stmt.orelse:
                    neg = _negated_read(stmt.test, flow, local)
                    if neg is None and isinstance(stmt.test, ast.BoolOp) and isinstance(stmt.test.op, ast.Or):
                        negs = [_negated_read(v, flow, local) for v in stmt.test.values]
                        held = held + [n for n in negs if n]
                    elif neg:
                        held = held + [neg]
                continue
            for field in ("body", "orelse"):
                inner = getattr(stmt, field, None)
                if isinstance(inner, list) and inner and isinstance(inner[0], ast.stmt):
                    walk(inner, held, local)

    walk(nxt.body, [], {})
    return findings


# ─── measured: the entry path, counted ────────────────────────────────────

PROBE_TEST = "qw_probe_test"
PROBE_OP = "qw_probe_op"


class _Recorder:
    def __init__(self, n_probes: int) -> None:
        self.evals = [0] * n_probes
        self.trues = [0] * n_probes
        self.ops: Dict[Tuple[int, int], List[int]] = {}
        self.orders = {"buy": 0, "sell": 0}

    def test(self, pid: int, value: Any) -> Any:
        self.evals[pid] += 1
        try:
            if value:
                self.trues[pid] += 1
        except Exception:  # noqa: BLE001 — an ambiguous truth value raises in the strategy's own `if`
            pass
        return value

    def op(self, pid: int, k: int, value: Any) -> Any:
        slot = self.ops.setdefault((pid, k), [0, 0])
        slot[0] += 1
        try:
            if value:
                slot[1] += 1
        except Exception:  # noqa: BLE001
            pass
        return value


# What a traced run may read twice. An operand a short-circuit never reached (`a and b`, with `a` false) is read after the
# test, in the same frame, only when reading it cannot change anything: names, attributes, subscripts, comparisons and the
# calls below. Any other call (a method of the strategy, a comprehension, a walrus) leaves that operand unread.
_PURE_NAME_CALLS = frozenset({"len", "abs", "min", "max", "bool", "float", "int", "round", "crossover"})
_PURE_ATTR_CALLS = frozenset({
    ("np", "isnan"), ("np", "isfinite"), ("np", "isinf"), ("np", "abs"), ("np", "max"), ("np", "min"), ("np", "all"),
    ("np", "any"), ("np", "mean"), ("pd", "isna"), ("pd", "isnull"), ("pd", "notna"), ("pd", "notnull"),
    ("math", "isnan"), ("math", "isfinite"), ("math", "isinf"),
})
_NOT_PURE = (ast.NamedExpr, ast.Lambda, ast.Await, ast.Yield, ast.YieldFrom, ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp)


def _pure_expr(node: ast.AST) -> bool:
    for n in ast.walk(node):
        if isinstance(n, _NOT_PURE):
            return False
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name):
                if f.id not in _PURE_NAME_CALLS:
                    return False
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                if (f.value.id, f.attr) not in _PURE_ATTR_CALLS:
                    return False
            else:
                return False
    return True


def _thunk(operand: ast.expr) -> ast.expr:
    """`lambda: <operand>` for an operand that is safe to read again; None for one that is not."""
    if not _pure_expr(operand):
        return ast.Constant(None)
    # A copy: the same node under two parents would be transformed twice by the restricted compile.
    return ast.Lambda(
        args=ast.arguments(posonlyargs=[], args=[], vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[]),
        body=copy.deepcopy(operand),
    )


class _Instrument(ast.NodeTransformer):
    """Wrap every `if` test in the class's methods (init excepted)."""

    def __init__(self, source: str, thunks: bool = False) -> None:
        self.source = source
        self.probes: List[Dict[str, Any]] = []
        self.loop_depth = 0
        # The traced run (trace_gates): each test also carries a tuple of thunks that read its operands, so an operand
        # a short-circuit never reached can still be read where it is safe to. Absent, the tree is the counted one.
        self.thunks = thunks

    def _text(self, node: ast.AST) -> str:
        seg = ast.get_source_segment(self.source, node) or ""
        return " ".join(seg.split())

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        if node.name == "init":
            return node
        return self.generic_visit(node)

    def _loop(self, node: ast.AST) -> ast.AST:
        self.loop_depth += 1
        out = self.generic_visit(node)
        self.loop_depth -= 1
        return out

    visit_For = _loop
    visit_While = _loop

    def visit_If(self, node: ast.If) -> ast.AST:
        pid = len(self.probes)
        test = node.test
        if isinstance(test, ast.BoolOp):
            joiner = "and" if isinstance(test.op, ast.And) else "or"
            operands = list(test.values)
        else:
            joiner = None
            operands = [test]
        self.probes.append({
            "id": pid,
            "line": node.lineno,
            "joiner": joiner,
            "operands": [self._text(o) for o in operands],
            "guard": _ends_in_exit(node.body) and not node.orelse,
            "inLoop": self.loop_depth > 0,
        })
        wrapped = [
            ast.Call(func=ast.Name(id=PROBE_OP, ctx=ast.Load()),
                     args=[ast.Constant(pid), ast.Constant(k), o], keywords=[])
            for k, o in enumerate(operands)
        ]
        inner: ast.expr = ast.BoolOp(op=test.op, values=wrapped) if joiner else wrapped[0]
        args: List[ast.expr] = [ast.Constant(pid), inner]
        if self.thunks:
            args.append(ast.Tuple(elts=[_thunk(o) for o in operands], ctx=ast.Load()))
        node.test = ast.copy_location(
            ast.Call(func=ast.Name(id=PROBE_TEST, ctx=ast.Load()), args=args, keywords=[]),
            test,
        )
        self.generic_visit(node)
        return node


def _is_order_call(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in ("buy", "sell") and isinstance(node.func.value, ast.Name) and node.func.value.id == "self":
            return node.func.attr
    return None


def _entry_paths(cls: ast.ClassDef, probes_by_line: Dict[int, int], guards_with_orders: bool = False) -> List[Dict[str, Any]]:
    """For every `self.buy`/`self.sell` call: the gates on its way, in order —
    each `if` it sits inside (and which branch), and each early-exit guard
    before it in an enclosing block.

    `guards_with_orders`: an early-exit `if` that itself holds an order (`if self.position: ...self.sell()...; return`) is
    a guard of what follows it too. The counted run leaves it out (it names the path that got furthest, and that `if` is
    where the next path begins); the traced run (`trace_gates`) needs it, or a bar the exit returned at reads as unexplained."""
    paths: List[Dict[str, Any]] = []

    def contains_order(stmts: List[ast.stmt]) -> bool:
        return any(_is_order_call(n) for s in stmts for n in ast.walk(s))

    def walk(body: List[ast.stmt], gates: List[Tuple[int, bool]]) -> None:
        gates = list(gates)
        for stmt in body:
            for node in ast.walk(stmt) if not isinstance(stmt, (ast.If, ast.For, ast.While, ast.With, ast.Try)) else []:
                side = _is_order_call(node)
                if side:
                    paths.append({"line": node.lineno, "side": side, "gates": list(gates)})
            if isinstance(stmt, ast.If):
                pid = probes_by_line.get(stmt.lineno)
                if pid is not None:
                    walk(stmt.body, gates + [(pid, True)])
                    walk(stmt.orelse, gates + [(pid, False)])
                    if _ends_in_exit(stmt.body) and not stmt.orelse and (guards_with_orders or not contains_order(stmt.body)):
                        gates = gates + [(pid, False)]
                continue
            for field in ("body", "orelse", "finalbody"):
                inner = getattr(stmt, field, None)
                if isinstance(inner, list) and inner and isinstance(inner[0], ast.stmt):
                    walk(inner, gates)

    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name != "init":
            walk(node.body, [])
    return paths


def instrument(code: str, thunks: bool = False) -> Tuple[ast.Module, List[Dict[str, Any]], List[Dict[str, Any]]]:
    tree = ast.parse(code, filename="<user_strategy>", mode="exec")
    cls = _strategy_class(tree)
    if cls is None:
        raise ValueError("no strategy class")
    # Paths are read off the ORIGINAL tree (lines are the trader's).
    pre = _Instrument(code)
    pre.visit(ast.parse(code))
    by_line = {p["line"]: p["id"] for p in pre.probes}
    paths = _entry_paths(_strategy_class(ast.parse(code)), by_line)
    inst = _Instrument(code, thunks)
    tree = inst.visit(tree)
    ast.fix_missing_locations(tree)
    return tree, inst.probes, paths


def summarize(probes: List[Dict[str, Any]], rec: _Recorder, paths: List[Dict[str, Any]], bars: int,
              sequences: List[Dict[str, Any]]) -> Dict[str, Any]:
    def gate_view(pid: int, branch: bool) -> Dict[str, Any]:
        p = probes[pid]
        evals, trues = rec.evals[pid], rec.trues[pid]
        passed = trues if branch else evals - trues
        ops = []
        for k, text in enumerate(p["operands"]):
            e, t = rec.ops.get((pid, k), [0, 0])
            ops.append({"text": text, "evaluated": e, "true": t})
        return {"line": p["line"], "branch": branch, "guard": p["guard"], "joiner": p["joiner"],
                "reached": evals, "passed": passed, "operands": ops, "unit": "times" if p["inLoop"] else "bars"}

    views = []
    for path in paths:
        gates = [gate_view(pid, br) for pid, br in path["gates"]]
        blocker = next((g for g in gates if g["passed"] == 0), None)
        depth = gates.index(blocker) if blocker else len(gates)
        views.append({"line": path["line"], "side": path["side"], "gates": gates,
                      "blocker": blocker, "depth": depth})
    # The path that got furthest names the cause; ties go to the most bars at its blocker.
    views.sort(key=lambda v: (v["depth"], v["blocker"]["reached"] if v["blocker"] else 0), reverse=True)
    return {
        "bars": bars,
        "orderCalls": dict(rec.orders),
        "paths": views,
        "sequences": sequences,
    }


def diagnose(code: str, df, *, compile_tree: Callable[[ast.Module], Any], build_globals: Callable[[], Dict[str, Any]],
             extract_class: Callable[[Dict[str, Any]], type], prepare_class: Optional[Callable[[type], None]] = None,
             cash: float = 1_000_000) -> Dict[str, Any]:
    """Run `code` once over `df` with its `if` tests counted and its orders stubbed.

    `cash`: the account the code's `self.equity` reads. A zero-trade run passes its own (round 96, B2): on a
    $1,000,000 stand-in a size the code floors to zero shares never floors, and the order looked reached.
    """
    tree, probes, paths = instrument(code)
    compiled = compile_tree(tree)
    rec = _Recorder(len(probes))
    ns = build_globals()
    ns[PROBE_TEST] = rec.test
    ns[PROBE_OP] = rec.op
    exec(compiled, ns)  # noqa: S102 — the same restricted compile and namespace as /run
    cls = extract_class(ns)
    if prepare_class is not None:
        prepare_class(cls)

    class _Flat(cls):  # type: ignore[misc, valid-type]
        def buy(self, *a, **k):  # the position stays flat: a zero-order run's state, bar for bar
            rec.orders["buy"] += 1
            return None

        def sell(self, *a, **k):
            rec.orders["sell"] += 1
            return None

    _Flat.__name__ = _Flat.__qualname__ = cls.__name__
    log: List[Dict[str, Any]] = []
    token = _ict._SEQUENCE_LOG.set(log)
    try:
        Backtest(df, _Flat, cash=cash, commission=0.0, exclusive_orders=True).run()
    finally:
        _ict._SEQUENCE_LOG.reset(token)
    return summarize(probes, rec, paths, len(df), log)


# ─── traced: which entry conditions held, at the bars asked ───────────────
#
# Round r103 P5: a trader's live trade the rule did not take read "Flat. At the 3 Feb close its entry conditions were not
# all met", and nothing said which of his two conditions (a 20-day breakout, a 50/200 filter) kept the rule out. The
# counted run above says it over ALL bars. This says it at the bars asked (the bar before each live entry), and only
# when it can be proved:
#
#   * the REAL run, orders kept, through every wrapper `/run` puts around the class (`run` is /run's own, handed a class
#     whose `if` tests are read), so a condition is read in the frame that decided it — the locals, the state, the bar;
#   * a short-circuited operand (`a and b`, `a` false) is read after the test only where reading cannot change anything
#     (`_pure_expr`); any other stays unknown, and unknown is never said as held;
#   * the traced run's trade list must equal the plain run's, and at every bar asked the gates must predict, side by side,
#     whether an order was placed — which the trades confirm (an order placed at bar t fills at t + 1). A bar the model of
#     the code's control flow does not explain exactly is left out, with no reason given for it;
#   * the code's orders must all sit in `next()`, as plain statements outside any loop.
# Booleans and the source text of each condition only — never a value.

TRACE_VERSION = 1
TRACE_MAX_BARS = 200
_COND_COMMENT = re.compile(r"^#\s*cond\s*:\s*(.+?)\s*$", re.IGNORECASE)
LABEL_MAX = 160
TEXT_MAX = 200


def _truth(value: Any) -> Optional[bool]:
    try:
        return bool(value)
    except Exception:  # noqa: BLE001 — an ambiguous truth value (an array) is not a boolean
        return None


class _TraceRecorder:
    def __init__(self, wanted: Set[int]) -> None:
        self.wanted = wanted
        self.bar = -1
        self.visited: Set[int] = set()
        self.ops: Dict[Tuple[int, int], Optional[bool]] = {}
        self.events: Dict[int, List[Dict[str, Any]]] = {b: [] for b in wanted}

    def enter(self, bar: int) -> None:
        self.bar = bar
        self.ops.clear()
        if bar in self.wanted:
            self.visited.add(bar)

    def op(self, pid: int, k: int, value: Any) -> Any:
        if self.bar in self.wanted:
            self.ops[(pid, k)] = _truth(value)
        return value

    def test(self, pid: int, value: Any, thunks: Tuple[Any, ...] = ()) -> Any:
        if self.bar not in self.wanted:
            return value
        states: List[Optional[bool]] = []
        for k, thunk in enumerate(thunks):
            if (pid, k) in self.ops:
                states.append(self.ops.pop((pid, k)))
            elif thunk is None:
                states.append(None)
            else:
                try:
                    states.append(_truth(thunk()))
                except Exception:  # noqa: BLE001 — a read that raises is not a state
                    states.append(None)
        self.events[self.bar].append({"pid": pid, "value": _truth(value), "ops": states})
        return value


def condition_labels(code: str) -> Dict[int, str]:
    """The `# cond: ...` comments of the code, by line: the trader's own words for a condition, as the code's writer set them."""
    out: Dict[int, str] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type != tokenize.COMMENT:
                continue
            m = _COND_COMMENT.match(tok.string)
            label = " ".join(m.group(1).split()) if m else ""
            if label and len(label) <= LABEL_MAX and label.isprintable():
                out[tok.start[0]] = label
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return {}
    return out


def _next_paths(cls: ast.ClassDef, nxt: ast.FunctionDef, probes_by_line: Dict[int, int]) -> Optional[List[Dict[str, Any]]]:
    """The entry paths of `next()` when its control flow is one this module can model exactly, else None."""
    for m in cls.body:
        if isinstance(m, ast.FunctionDef) and m is not nxt and any(_is_order_call(n) for n in ast.walk(m)):
            return None  # an order placed from another method: the gates of this one say nothing of it
    parent: Dict[ast.AST, ast.AST] = {}
    for node in ast.walk(nxt):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    n_orders = 0
    for node in ast.walk(nxt):
        if not _is_order_call(node):
            continue
        n_orders += 1
        up = parent.get(node)
        if not (isinstance(up, ast.Expr) or (isinstance(up, ast.Assign) and up.value is node)):
            return None  # an order inside an expression (a conditional, a lambda): its condition is not a statement's
        while up is not None and up is not nxt:
            if isinstance(up, (ast.For, ast.While, ast.AsyncFor, ast.FunctionDef, ast.Lambda, ast.ExceptHandler)):
                return None
            up = parent.get(up)
    paths = _entry_paths(ast.ClassDef(name="_next_only", bases=[], keywords=[], body=[nxt], decorator_list=[]), probes_by_line, guards_with_orders=True)
    if n_orders == 0 or len(paths) != n_orders:
        return None
    return paths


def trace_gates(
    code: str,
    bars: List[int],
    *,
    plain_trades: List[Dict[str, Any]],
    trade_from: int,
    run: Callable[[type], Dict[str, Any]],
    compile_tree: Callable[[ast.Module], Any],
    build_globals: Callable[[], Dict[str, Any]],
    extract_class: Callable[[Dict[str, Any]], type],
    prepare_class: Optional[Callable[[type], None]] = None,
) -> Dict[str, Any]:
    """Which entry conditions held at `bars` (the frame's bar indices, warm-up included), proved against the plain run.

    `run(cls)` is /run's own run of a class, every wrapper in place; it returns the adapted result. `plain_trades` is
    the plain run's trade list; `trade_from` the warm-up bars, so a bar reported is the window's own index (a trade's
    `entryIndex`). Returns `{"version", "bars": {"<window index>": {"paths": [...]}}}`, or `{"version", "withheld": why}`.
    """
    def withheld(why: str) -> Dict[str, Any]:
        return {"version": TRACE_VERSION, "withheld": why}

    wanted = {int(b) for b in bars if int(b) >= trade_from}
    if not wanted:
        return withheld("no bar asked")
    tree, probes, _all_paths = instrument(code, thunks=True)
    orig = ast.parse(code)
    cls_o = _strategy_class(orig)
    nxt = _method(cls_o, "next") if cls_o else None
    if cls_o is None or nxt is None:
        return withheld("no next()")
    by_line = {p["line"]: p["id"] for p in probes}
    paths = _next_paths(cls_o, nxt, by_line)
    if paths is None:
        return withheld("the entry path is not one this can read exactly")

    # The trader's words, where the code's writer set them: a `# cond:` comment on the operand's own line, or on the one
    # assignment of a name that is the whole operand.
    labels = condition_labels(code)
    assigned: Dict[str, List[ast.Assign]] = {}
    for n in ast.walk(nxt):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            assigned.setdefault(n.targets[0].id, []).append(n)
    by_name = {name: labels.get(nodes[0].end_lineno or 0) for name, nodes in assigned.items() if len(nodes) == 1}
    ifs = {n.lineno: n for n in ast.walk(nxt) if isinstance(n, ast.If)}
    operand_label: Dict[Tuple[int, int], Optional[str]] = {}
    for p in probes:
        node = ifs.get(p["line"])
        if node is None:
            continue
        ops = list(node.test.values) if isinstance(node.test, ast.BoolOp) else [node.test]
        ends = [o.end_lineno for o in ops]
        for k, o in enumerate(ops):
            label = labels.get(o.end_lineno or 0) if ends.count(o.end_lineno) == 1 else None
            if label is None and isinstance(o, ast.Name):
                label = by_name.get(o.id)
            operand_label[(p["id"], k)] = label

    rec = _TraceRecorder(wanted)
    compiled = compile_tree(tree)
    ns = build_globals()
    ns[PROBE_TEST] = rec.test
    ns[PROBE_OP] = rec.op
    exec(compiled, ns)  # noqa: S102 — the same restricted compile and namespace as /run
    cls = extract_class(ns)
    if prepare_class is not None:
        prepare_class(cls)

    class _Traced(cls):  # type: ignore[misc, valid-type]
        def next(self):
            rec.enter(len(self.data) - 1)
            return super().next()

    _Traced.__name__ = _Traced.__qualname__ = cls.__name__
    traced = run(_Traced)

    if not _same_trades(plain_trades, traced.get("trades") or []):
        return withheld("the traced run's trades are not the plain run's")

    entered: Dict[int, Set[str]] = {}
    for t in traced.get("trades") or []:
        i = t.get("entryIndex")
        if isinstance(i, int) and t.get("direction") in ("long", "short"):
            entered.setdefault(i - 1, set()).add(t["direction"])

    def gate_view(pid: int, required: bool, ev: Dict[str, Any]) -> Dict[str, Any]:
        p = probes[pid]
        operands = []
        for k, text in enumerate(p["operands"]):
            operands.append({
                "text": text if len(text) <= TEXT_MAX else text[: TEXT_MAX - 1] + "…",
                "label": operand_label.get((pid, k)),
                "value": ev["ops"][k] if k < len(ev["ops"]) else None,
            })
        return {"line": p["line"], "required": required, "joiner": p["joiner"], "guard": p["guard"], "operands": operands}

    out: Dict[str, Any] = {}
    for b in sorted(wanted):
        if b not in rec.visited:
            continue
        # A test on an entry path is read once a bar: no order sits in a loop or another method (`_next_paths`), so nothing on
        # a path can run twice.
        by_pid: Dict[int, Dict[str, Any]] = {ev["pid"]: ev for ev in rec.events[b]}
        explained = True
        placed = {"long": False, "short": False}
        shown: List[Dict[str, Any]] = []
        for path in paths:
            passed: List[Dict[str, Any]] = []
            blocker: Optional[Dict[str, Any]] = None
            for pid, required in path["gates"]:
                ev = by_pid.get(pid)
                if ev is None:
                    explained = False  # every gate before it held, yet it was never read: a flow this does not model
                    break
                view = gate_view(pid, required, ev)
                if ev["value"] == required:
                    passed.append(view)
                else:
                    blocker = view
                    break
            side = "long" if path["side"] == "buy" else "short"
            if blocker is None and explained:
                placed[side] = True
            shown.append({"side": path["side"], "line": path["line"], "passed": passed, "blocker": blocker})
        asked_entries = entered.get(b - trade_from, set())
        if not explained or any(placed[s] != (s in asked_entries) for s in ("long", "short")):
            continue
        out[str(b - trade_from)] = {"paths": shown}
    return {"version": TRACE_VERSION, "bars": out, "asked": len(wanted), "explained": len(out)}


def _same_trades(a: List[Dict[str, Any]], b: List[Dict[str, Any]]) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        for key in ("entryIndex", "exitIndex", "direction", "exitType"):
            if x.get(key) != y.get(key):
                return False
        rx, ry = x.get("returnPct"), y.get("returnPct")
        if rx != ry and not (isinstance(rx, (int, float)) and isinstance(ry, (int, float)) and math.isclose(rx, ry, rel_tol=1e-9, abs_tol=1e-12)):
            return False
    return True
