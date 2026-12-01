#!/usr/bin/env python3
"""
Plots for the PyPy JIT study.

Inputs (produced by tracing_pypy.py via run_tracing.sh):
    --jit DIR        JIT on, light hooks: clean timings, events, counters
    --nojit DIR      JIT off baseline (optional, enables speed-up / break-even)
    --detailed DIR   JIT on with operations hook + PYPYLOG (jit.log), optional:
                     enables the "what was compiled" and optimisation plots

Questions each figure answers:
    01  How long does each iteration take, and when do the JIT's compilations
        and aborts happen relative to that?
    02  What is the speed-up over no JIT, and when has the JIT paid for itself?
    03  How much of each iteration is spent tracing / generating machine code?
    04  What does the JIT decide over time (loops, bridges, aborts), and when
        does it settle?
    05  Why does it abort traces, and where?
    06  Which Python functions ended up in compiled traces?
    07  What did the optimiser do to the traces (ops/guards before vs after)?
    08  How often were compiled loops / bridges entered (guard-failure proxy)?
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 130,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

KIND_COLORS = {
    "loop": "#1f77b4",
    "entry bridge": "#2ca02c",
    "bridge": "#ff7f0e",
    "trace abort": "#d62728",
    "trace too long": "#9467bd",
}
ROW_ORDER = ["loop", "entry bridge", "bridge", "trace abort", "trace too long"]
TIME_TO_MS = {"s": 1e3, "ms": 1.0, "us": 1e-3, "ns": 1e-6}

summary_lines = []
skipped = []


def say(line=""):
    summary_lines.append(line)
    print(line)


def skip(figure, reason):
    skipped.append((figure, reason))
    print(f"[skipped] {figure}: {reason}")


# ==================================================
# Loading
# ==================================================

def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


class Run:
    def __init__(self, directory):
        self.dir = Path(directory)
        rows = [r for r in read_jsonl(self.dir / "timings.jsonl") if r.get("success", True)]
        rows.sort(key=lambda r: r["iteration"])
        self.rows = rows
        self.iters = np.array([r["iteration"] for r in rows])
        self.ms = np.array([r["duration_ns"] / 1e6 for r in rows])
        self.events = read_jsonl(self.dir / "jit_events.jsonl")
        stats_path = self.dir / "jit_stats.json"
        self.stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}


def kind_of(event):
    kind = event.get("event")
    if kind == "compile":
        return event.get("compilation_type") or "unknown"
    if kind == "trace_abort":
        return "trace abort"
    if kind == "trace_too_long":
        return "trace too long"
    return None


# ==================================================
# Small statistics helpers
# ==================================================

def rolling_median(y, window):
    out = np.empty(len(y))
    for i in range(len(y)):
        out[i] = np.median(y[max(0, i - window + 1): i + 1])
    return out


def steady_state(ms):
    k = max(5, len(ms) // 5)
    return float(np.median(ms[-k:]))


def baseline_ms(nojit):
    ms = nojit.ms
    return float(np.median(ms[len(ms) // 5:]))


def warmup_iteration(rolling, steady, tolerance=0.10):
    """First iteration from which the rolling median stays within tolerance of steady state."""
    above = np.where(rolling > steady * (1 + tolerance))[0]
    if len(above) == 0:
        return 0
    return int(min(above[-1] + 1, len(rolling) - 1))


# ==================================================
# Shared drawing helper
# ==================================================

def event_rows(events):
    present = {kind_of(e) for e in events} - {None}
    return [k for k in ROW_ORDER if k in present] + sorted(present - set(ROW_ORDER))


def draw_event_rows(ax, events, size_by_ops=False):
    rows = event_rows(events)
    if not rows:
        ax.text(0.5, 0.5, "no JIT events recorded", ha="center", va="center", transform=ax.transAxes)
        ax.set_yticks([])
        return rows
    for yi, kind in enumerate(rows):
        evs = [e for e in events if kind_of(e) == kind]
        x = [e.get("iteration", 0) for e in evs]
        if size_by_ops and any(e.get("n_ops") for e in evs):
            sizes = np.clip([20 + 1.5 * (e.get("n_ops") or 0) for e in evs], 20, 400)
        else:
            sizes = 40
        marker = "x" if kind.startswith("trace") else "o"
        ax.scatter(x, [yi] * len(x), s=sizes, marker=marker,
                   color=KIND_COLORS.get(kind, "gray"), alpha=0.6, linewidths=1.3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    return rows


# ==================================================
# 01 performance over time (+ decisions rug)
# ==================================================

def fig_performance(jit, nojit, window, outdir):
    fig, (ax, rug) = plt.subplots(
        2, 1, figsize=(12, 7.5), sharex=True,
        gridspec_kw={"height_ratios": [4, 1.3], "hspace": 0.1})

    if nojit is not None:
        base = baseline_ms(nojit)
        ax.scatter(nojit.iters, nojit.ms, s=12, color="0.55", alpha=0.45, label="JIT off (each iteration)")
        ax.axhline(base, color="0.35", ls="--", lw=1.3, label=f"JIT off median: {base:.2f} ms")

    ax.scatter(jit.iters, jit.ms, s=14, color="C0", alpha=0.45, label="JIT on (each iteration)")
    rolling = rolling_median(jit.ms, window)
    ax.plot(jit.iters, rolling, color="C0", lw=2.2, label=f"JIT on, rolling median ({window} it.)")
    steady = steady_state(jit.ms)
    ax.axhline(steady, color="C0", ls=":", lw=1.4, label=f"JIT on steady state: {steady:.2f} ms")

    warm = warmup_iteration(rolling, steady)
    ax.axvline(jit.iters[warm], color="k", ls="--", lw=1)
    ax.annotate(f"warm-up over\nat iteration {jit.iters[warm]}",
                xy=(jit.iters[warm], steady), xytext=(10, 35), textcoords="offset points",
                fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))

    ax.set_yscale("log")
    ax.set_ylabel("iteration time [ms] (log scale)")
    ax.set_title("Performance over time, aligned with JIT activity")
    ax.legend(fontsize=8, ncol=2)

    draw_event_rows(rug, jit.events)
    rug.set_xlabel("iteration (-1 = setup, before the first call)")
    rug.set_title("JIT events in each iteration", fontsize=9, loc="left")

    fig.savefig(outdir / "01_performance_over_time.png", bbox_inches="tight")
    plt.close(fig)
    return rolling, steady, warm


# ==================================================
# 02 speed-up and break-even
# ==================================================

def fig_speedup(jit, nojit, rolling, steady, warm, outdir):
    base = baseline_ms(nojit)
    speedup = base / rolling
    saved = np.cumsum(base - jit.ms) / 1e3  # seconds

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True,
                                   gridspec_kw={"hspace": 0.12})
    ax1.plot(jit.iters, speedup, color="C0", lw=2)
    ax1.axhline(1.0, color="k", lw=1)
    ax1.axhline(base / steady, color="C0", ls=":", lw=1.3,
                label=f"steady-state speed-up: {base / steady:.2f}x")
    ax1.axvline(jit.iters[warm], color="k", ls="--", lw=1, label=f"warm-up over (it. {jit.iters[warm]})")
    ax1.set_ylabel("speed-up vs JIT off\n(JIT-off median / JIT rolling median)")
    ax1.set_title("Speed-up of PyPy JIT over PyPy without JIT")
    ax1.legend(fontsize=9)

    ax2.fill_between(jit.iters, saved, 0, where=saved >= 0, color="C2", alpha=0.35, interpolate=True)
    ax2.fill_between(jit.iters, saved, 0, where=saved < 0, color="C3", alpha=0.35, interpolate=True)
    ax2.plot(jit.iters, saved, color="k", lw=1.3)
    ax2.axhline(0, color="k", lw=1)

    negative = np.where(saved <= 0)[0]
    if saved[-1] <= 0:
        break_even = None
        note = "JIT has not paid for itself within this run"
    elif len(negative) == 0:
        break_even = 0
        note = "JIT was ahead from the first iteration"
    else:
        break_even = int(negative[-1] + 1)
        note = f"break-even at iteration {jit.iters[break_even]}"
        ax2.axvline(jit.iters[break_even], color="C2", ls="--", lw=1.3)
    ax2.set_title(note, fontsize=10, loc="left")
    ax2.set_ylabel("cumulative time saved vs JIT off [s]\n(above 0 = JIT is ahead)")
    ax2.set_xlabel("iteration")

    fig.savefig(outdir / "02_speedup_and_break_even.png", bbox_inches="tight")
    plt.close(fig)
    return base, break_even, float(saved[-1])


# ==================================================
# 03 compile cost share (needs counter_times)
# ==================================================

def time_counter_deltas(run, token):
    key = None
    for r in run.rows:
        for k in (r.get("counter_times") or {}):
            if token in str(k).upper():
                key = k
                break
        if key:
            break
    if key is None:
        return None
    vals = np.array([((r.get("counter_times") or {}).get(key) or 0) for r in run.rows], float)
    before = (((run.stats.get("jit_snapshot_before") or {}).get("counter_times") or {}).get(key)) or 0
    return np.diff(np.concatenate([[before], vals]))


def fig_cost_share(jit, unit, outdir):
    tracing = time_counter_deltas(jit, "TRACING")
    backend = time_counter_deltas(jit, "BACKEND")
    if tracing is None or backend is None or (tracing.sum() + backend.sum()) <= 0:
        skip("03_compile_cost", "no TRACING/BACKEND counter_times in timings.jsonl (all zero or missing)")
        return None
    k = TIME_TO_MS[unit]
    tracing, backend = tracing * k, backend * k
    execution = np.clip(jit.ms - tracing - backend, 0, None)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True,
                                   gridspec_kw={"hspace": 0.12})
    ax1.bar(jit.iters, execution, color="0.75", label="running (interpreter + compiled code)")
    ax1.bar(jit.iters, tracing, bottom=execution, color="C3", label="JIT tracing")
    ax1.bar(jit.iters, backend, bottom=execution + tracing, color="C1", label="JIT backend (machine code generation)")
    ax1.set_ylabel("time in iteration [ms]")
    ax1.set_title("Where each iteration's time goes (tracing/backend time as reported by PyPy)")
    ax1.legend(fontsize=9)

    cumulative_compile = np.cumsum(tracing + backend)
    share = 100 * cumulative_compile / np.cumsum(jit.ms)
    ax2.plot(jit.iters, cumulative_compile, color="C3", lw=2, label="cumulative tracing + backend [ms]")
    ax2.set_ylabel("cumulative JIT compile time [ms]")
    ax2.set_xlabel("iteration")
    ax3 = ax2.twinx()
    ax3.plot(jit.iters, share, color="k", lw=1.3, ls="--", label="share of total run time [%]")
    ax3.set_ylabel("share of cumulative run time [%]")
    ax3.grid(False)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=9, loc="center right")

    fig.savefig(outdir / "03_compile_cost.png", bbox_inches="tight")
    plt.close(fig)
    return float(tracing.sum()), float(backend.sum())


# ==================================================
# 04 decisions timeline
# ==================================================

def fig_decisions(events, defaults, source, outdir):
    if not any(kind_of(e) for e in events):
        skip("04_jit_decisions", "no JIT events recorded")
        return
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [1.4, 1], "hspace": 0.12})
    rows = draw_event_rows(ax1, events, size_by_ops=True)
    params = ", ".join(f"{k}={defaults[k]}" for k in
                       ("threshold", "function_threshold", "trace_eagerness", "trace_limit")
                       if k in defaults)
    title = "JIT decisions over time"
    if params:
        title += f"\nPyPy defaults: {params}"
    ax1.set_title(title + f"   (events from: {source})", fontsize=10)
    if any(e.get("n_ops") for e in events):
        ax1.text(1.0, 1.02, "marker size ~ trace size (ops after optimisation)",
                 transform=ax1.transAxes, ha="right", fontsize=8)

    its_all = [e.get("iteration", 0) for e in events if kind_of(e)]
    xs = np.arange(min(its_all), max(its_all) + 1)
    for kind in rows:
        its = np.sort([e.get("iteration", 0) for e in events if kind_of(e) == kind])
        ax2.step(xs, np.searchsorted(its, xs, side="right"), where="post",
                 color=KIND_COLORS.get(kind, "gray"), lw=2, label=kind)
    ax2.set_ylabel("cumulative number of events")
    ax2.set_xlabel("iteration (-1 = setup, before the first call)")
    ax2.legend(fontsize=9)
    ax2.set_title("Flat lines = the JIT has settled", fontsize=9, loc="left")

    fig.savefig(outdir / "04_jit_decisions.png", bbox_inches="tight")
    plt.close(fig)


# ==================================================
# 05 aborts
# ==================================================

def fig_aborts(events, outdir):
    aborts = [e for e in events if e.get("event") in ("trace_abort", "trace_too_long")]
    if not aborts:
        skip("05_aborts", "no trace aborts / trace-too-long events recorded")
        return
    reasons = Counter((e.get("reason") if e["event"] == "trace_abort" else None) or "trace-too-long hook"
                      for e in aborts)
    where = Counter(e.get("code") or str(e.get("greenkey"))[:60] for e in aborts)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"wspace": 0.6})
    labels, values = zip(*reasons.most_common())
    ax1.barh(range(len(labels)), values, color="C3")
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels(labels, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel("number of aborted traces")
    ax1.set_title("Why tracing was aborted")

    top = where.most_common(10)
    labels, values = zip(*top)
    ax2.barh(range(len(labels)), values, color="C3")
    ax2.set_yticks(range(len(labels)))
    ax2.set_yticklabels([l[:55] for l in labels], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("number of aborted traces")
    ax2.set_title("Where (code being traced)")

    fig.savefig(outdir / "05_aborts.png", bbox_inches="tight")
    plt.close(fig)


# ==================================================
# 06 what was compiled
# ==================================================

def fig_compiled_code(events, outdir):
    compiled = [e for e in events if e.get("event") == "compile"]
    detailed = any(e.get("code_locations") for e in compiled)
    counts = Counter()
    for e in compiled:
        locations = e.get("code_locations") if detailed else ([e["code"]] if e.get("code") else [])
        for loc in set(locations or []):
            counts[loc] += 1
    if not counts:
        skip("06_compiled_code", "compile events carry no code information")
        return
    top = counts.most_common(15)
    labels, values = zip(*top)
    fig, ax = plt.subplots(figsize=(11, 0.4 * len(top) + 2))
    ax.barh(range(len(labels)), values, color="C0")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([l[:70] for l in labels], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("number of compiled traces containing this function")
    ax.set_title("Python code that ended up in compiled traces" if detailed else
                 "Code at the start of compiled traces (run the detailed pass for inlined functions too)")
    fig.savefig(outdir / "06_compiled_code.png", bbox_inches="tight")
    plt.close(fig)


# ==================================================
# PYPYLOG parsing
# ==================================================

SECTION_START = re.compile(r"^\[[0-9a-fA-F]+\]\s+\{(\S+)")
SECTION_END = re.compile(r"^\[[0-9a-fA-F]+\]\s+(\S+)\}")
OP_LINE = re.compile(r"^\s*(?:\+\d+:\s*)?(?:[a-z]+\d+\s*=\s*)?([a-z][a-z_0-9]*)\(")
SKIP_OPS = {"debug_merge_point", "enter_portal_frame", "leave_portal_frame", "jit_debug"}
SUMMARY_LINE = re.compile(r"^\s*(.+?):\s+(-?\d+(?:\.\d+)?)(?:\s+(-?\d+(?:\.\d+)?))?\s*$")
BACKEND_LINE = re.compile(r"^\s*(TargetToken\((\d+)\)|bridge (\d+)|entry (\d+)):(\d+)\s*$")


def count_ops(body):
    ops = Counter()
    for line in body:
        if not line or line.lstrip().startswith("#"):
            continue
        m = OP_LINE.match(line)
        if m and m.group(1) not in SKIP_OPS:
            ops[m.group(1)] += 1
    return ops


def parse_pypylog(path):
    """Returns (traces, jit_summary, backend_counts).

    traces: list of dicts {kind, order, iteration, noopt: Counter|None, opt: Counter}
    """
    traces, jit_summary, backend = [], {}, []
    current_iteration = None
    last_noopt = None
    stack = []

    def handle(name, body):
        nonlocal current_iteration, last_noopt
        if name == "sebs-iter":
            for line in body:
                m = re.search(r"iteration\s+(\d+)", line)
                if m:
                    current_iteration = int(m.group(1))
        elif name.startswith("jit-log-noopt"):
            last_noopt = {"kind": "bridge" if name.endswith("bridge") else "loop", "ops": count_ops(body)}
        elif name.startswith("jit-log-opt"):
            kind = "bridge" if name.endswith("bridge") else "loop"
            paired = last_noopt if last_noopt and last_noopt["kind"] == kind else None
            traces.append({
                "kind": kind,
                "order": len(traces),
                "iteration": current_iteration,
                "noopt": paired["ops"] if paired else None,
                "opt": count_ops(body),
            })
            last_noopt = None
        elif name == "jit-summary":
            for line in body:
                m = SUMMARY_LINE.match(line)
                if m:
                    jit_summary[m.group(1).strip()] = [float(g) for g in m.groups()[1:] if g is not None]
        elif name == "jit-backend-counts":
            for line in body:
                m = BACKEND_LINE.match(line)
                if m:
                    text = m.group(1)
                    kind = "loop" if text.startswith("TargetToken") else ("bridge" if text.startswith("bridge") else "entry")
                    number = m.group(2) or m.group(3) or m.group(4)
                    backend.append({"kind": kind, "number": int(number), "count": int(m.group(5))})

    with open(path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            m = SECTION_START.match(line)
            if m:
                stack.append((m.group(1), []))
                continue
            m = SECTION_END.match(line)
            if m and stack:
                names = [s[0] for s in stack]
                if m.group(1) in names:
                    while stack:
                        name, body = stack.pop()
                        handle(name, body)
                        if name == m.group(1):
                            break
                continue
            if stack:
                stack[-1][1].append(line)
    return traces, jit_summary, backend


# ==================================================
# 07 optimisation effect
# ==================================================

def grouped_barh(ax, names, before, after, title):
    y = np.arange(len(names))
    ax.barh(y - 0.2, before, height=0.4, color="C0", label="before optimisation")
    ax.barh(y + 0.2, after, height=0.4, color="C2", label="after optimisation")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
    for yi, (b, a) in enumerate(zip(before, after)):
        change = "new" if b == 0 else f"{100 * (a - b) / b:+.0f}%"
        ax.text(max(a, b), yi, "  " + change, va="center", fontsize=7)


def fig_optimization(traces, outdir):
    pairs = [t for t in traces if t["noopt"] is not None]
    if not pairs:
        skip("07_optimization", "no jit-log-noopt / jit-log-opt trace pairs found in jit.log")
        return None
    kinds = np.array([t["kind"] for t in pairs])
    before = np.array([max(sum(t["noopt"].values()), 1) for t in pairs], float)
    after = np.array([max(sum(t["opt"].values()), 1) for t in pairs], float)
    reduction = 100 * (1 - after / before)
    order = np.array([t["order"] for t in pairs])

    fig, axs = plt.subplots(2, 2, figsize=(15, 10), gridspec_kw={"hspace": 0.35, "wspace": 0.45})

    ax = axs[0, 0]
    for kind, color in (("loop", "C0"), ("bridge", "C1")):
        m = kinds == kind
        if m.any():
            ax.scatter(before[m], after[m], s=30, alpha=0.7, color=color, label=f"{kind} (n={int(m.sum())})")
    lim = [1, max(before.max(), after.max()) * 1.3]
    ax.plot(lim, lim, "k--", lw=1, label="no change")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("operations in raw trace")
    ax.set_ylabel("operations after optimisation")
    ax.set_title("Trace size before vs after optimisation (below the line = optimiser removed work)", fontsize=9)
    ax.legend(fontsize=8)

    ax = axs[0, 1]
    for kind, color in (("loop", "C0"), ("bridge", "C1")):
        m = kinds == kind
        if m.any():
            ax.scatter(order[m], reduction[m], s=30, alpha=0.7, color=color, label=kind)
    ax.axhline(0, color="k", lw=1)
    ax.axhline(np.median(reduction), color="C3", ls="--", lw=1.3, label=f"median {np.median(reduction):.0f}%")
    ax.set_xlabel("compilation # (order in the log)")
    ax.set_ylabel("operations removed by the optimiser [%]")
    ax.set_title("Optimisation effect per compiled trace", fontsize=10)
    ax.legend(fontsize=8)

    agg_before, agg_after = Counter(), Counter()
    for t in pairs:
        agg_before.update(t["noopt"])
        agg_after.update(t["opt"])

    names = [n for n, _ in agg_before.most_common(12)]
    names += [n for n in agg_before if n.startswith("new") and n not in names][:4]
    names += [n for n, _ in (agg_after - agg_before).most_common(3) if n not in names]
    grouped_barh(axs[1, 0], names, [agg_before[n] for n in names], [agg_after[n] for n in names],
                 "Operations by type, summed over all compiled traces")

    guards = sorted({n for n in set(agg_before) | set(agg_after) if n.startswith("guard_")},
                    key=lambda n: -max(agg_before[n], agg_after[n]))[:8]
    grouped_barh(axs[1, 1], guards, [agg_before[n] for n in guards], [agg_after[n] for n in guards],
                 "Guards by type (each guard is a possible deoptimisation point)")

    total_b, total_a = sum(agg_before.values()), sum(agg_after.values())
    gb = sum(v for k, v in agg_before.items() if k.startswith("guard_"))
    ga = sum(v for k, v in agg_after.items() if k.startswith("guard_"))
    fig.suptitle(f"Optimiser effect: ops {total_b} -> {total_a} ({100 * (total_a - total_b) / max(total_b, 1):+.0f}%), "
                 f"guards {gb} -> {ga} ({100 * (ga - gb) / max(gb, 1):+.0f}%)", fontsize=12)
    fig.text(0.5, 0.005, "Note: the optimised version of a loop also contains its peeled preamble, "
             "so loops can grow while bridges usually shrink.", ha="center", fontsize=8)
    fig.savefig(outdir / "07_optimization_effect.png", bbox_inches="tight")
    plt.close(fig)

    with open(outdir / "trace_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["order", "kind", "iteration", "ops_before", "ops_after", "guards_before", "guards_after"])
        for t in pairs:
            g = lambda c: sum(v for k, v in c.items() if k.startswith("guard_"))
            w.writerow([t["order"], t["kind"], t["iteration"], sum(t["noopt"].values()),
                        sum(t["opt"].values()), g(t["noopt"]), g(t["opt"])])
    return reduction, (total_b, total_a, gb, ga)


# ==================================================
# 08 loop / bridge entry counts
# ==================================================

def fig_backend_counts(backend, outdir):
    if not backend:
        skip("08_entry_counts", "no jit-backend-counts section in jit.log")
        return None
    top = sorted(backend, key=lambda b: -b["count"])[:20]
    colors = {"loop": "C0", "bridge": "C1", "entry": "C2"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.35})
    ax1.barh(range(len(top)), [b["count"] for b in top], color=[colors[b["kind"]] for b in top])
    ax1.set_yticks(range(len(top)))
    ax1.set_yticklabels([f'{b["kind"]} #{b["number"]}' for b in top], fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xscale("log")
    ax1.set_xlabel("times entered (log scale)")
    ax1.set_title("Most frequently executed compiled loops / bridges")

    totals = {k: sum(b["count"] for b in backend if b["kind"] == k) for k in colors}
    ax2.bar(list(totals), list(totals.values()), color=[colors[k] for k in totals])
    ax2.set_yscale("log")
    ax2.set_ylabel("total entries (log scale)")
    ax2.set_title("Total by kind")
    loops, bridges = totals["loop"], totals["bridge"]
    fig.suptitle(f"Bridge entries / loop iterations = {bridges}/{loops} "
                 f"= {100 * bridges / max(loops, 1):.2f}%  (guard failures that landed in a compiled bridge)",
                 fontsize=10)
    fig.text(0.5, 0.0, "Guard failures with no bridge fall back to the interpreter and are not counted here.",
             ha="center", fontsize=8)
    fig.savefig(outdir / "08_entry_counts.png", bbox_inches="tight")
    plt.close(fig)
    return totals


# ==================================================
# Main
# ==================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jit", required=True, help="results dir of the JIT-on timing pass")
    ap.add_argument("--nojit", help="results dir of the --jit off baseline pass")
    ap.add_argument("--detailed", help="results dir of the detailed pass (operations hook + jit.log)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--window", type=int, default=10, help="rolling median window (iterations)")
    ap.add_argument("--counter-time-unit", choices=sorted(TIME_TO_MS), default="s",
                    help="unit of counter_times from get_stats_snapshot (default: seconds)")
    a = ap.parse_args()

    outdir = Path(a.output)
    outdir.mkdir(parents=True, exist_ok=True)

    jit = Run(a.jit)
    if not len(jit.ms):
        sys.exit(f"no successful iterations found in {a.jit}/timings.jsonl")
    nojit = Run(a.nojit) if a.nojit else None
    if nojit is not None and not len(nojit.ms):
        print(f"[warning] no timings in {a.nojit}; speed-up plots disabled")
        nojit = None
    det = Run(a.detailed) if a.detailed else None

    say(f"Benchmark: {jit.stats.get('benchmark')}   input size: {jit.stats.get('input_size')}   "
        f"iterations: {len(jit.ms)}")
    say(f"First iteration: {jit.ms[0]:.2f} ms   steady state (last 20%): {steady_state(jit.ms):.2f} ms   "
        f"-> first call is {jit.ms[0] / steady_state(jit.ms):.1f}x slower")

    rolling, steady, warm = fig_performance(jit, nojit, a.window, outdir)
    say(f"Warm-up (rolling median within 10% of steady state, and staying there): iteration {jit.iters[warm]}")

    if nojit is not None:
        base, break_even, saved = fig_speedup(jit, nojit, rolling, steady, warm, outdir)
        say(f"JIT off median: {base:.2f} ms   steady-state speed-up: {base / steady:.2f}x")
        say("Break-even: " + (f"iteration {jit.iters[break_even]}" if break_even is not None else "not reached in this run")
            + f"   cumulative time saved at the end: {saved:+.2f} s")
    else:
        skip("02_speedup_and_break_even", "no --nojit results given")

    totals = fig_cost_share(jit, a.counter_time_unit, outdir)
    if totals:
        say(f"JIT tracing time: {totals[0]:.1f} ms   backend time: {totals[1]:.1f} ms   "
            f"({100 * sum(totals) / jit.ms.sum():.1f}% of total run time; units assumed: {a.counter_time_unit})")

    source_run = det if det is not None and det.events else jit
    source_name = "detailed pass" if source_run is det else "timing pass"
    events = source_run.events
    fig_decisions(events, jit.stats.get("jit_defaults") or {}, source_name, outdir)
    fig_aborts(events, outdir)
    fig_compiled_code(events, outdir)

    counts = Counter(kind_of(e) for e in events if kind_of(e))
    say("JIT events (" + source_name + "): " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    overhead = sum(e.get("hook_overhead_ns", 0) for e in jit.events) / 1e6
    say(f"Time spent in the Python compile hook during the timing pass: {overhead:.2f} ms "
        f"(instrumentation overhead, already included in iteration times)")

    log_path = Path(a.detailed) / "jit.log" if a.detailed else None
    if log_path is not None and log_path.exists():
        traces, jit_summary, backend = parse_pypylog(log_path)
        result = fig_optimization(traces, outdir)
        if result:
            reduction, (tb, ta, gb, ga) = result
            say(f"Optimiser: median {np.median(reduction):.0f}% of ops removed per trace; "
                f"total ops {tb} -> {ta}; guards {gb} -> {ga}")
        totals = fig_backend_counts(backend, outdir)
        if totals:
            say(f"Compiled-code entries: loops {totals['loop']}, bridges {totals['bridge']}, entry bridges {totals['entry']}")
        if jit_summary:
            (outdir / "jit_summary.json").write_text(json.dumps(jit_summary, indent=2))
            say("jit-summary section from the log saved to jit_summary.json")
    else:
        skip("07_optimization / 08_entry_counts", "no --detailed dir or no jit.log in it")

    if skipped:
        say("")
        say("Skipped figures:")
        for figure, reason in skipped:
            say(f"  {figure}: {reason}")

    (outdir / "summary.txt").write_text("\n".join(summary_lines) + "\n")
    print(f"\nplots and summary.txt written to {outdir}")


if __name__ == "__main__":
    main()