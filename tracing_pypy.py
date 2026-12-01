#!/usr/bin/env python3
"""
PyPy JIT tracing and profiling for a real serverless-benchmarks benchmark.

One invocation = one "pass". run_tracing.sh runs three passes:
    JIT on,  light hooks            -> clean timings (what you report as performance)
    JIT off (pypy3 --jit off)       -> baseline for speed-up / break-even
    JIT on,  JIT_HOOK_OPERATIONS=1  -> detailed pass with PYPYLOG (what the JIT did)

Outputs (in TRACE_OUTPUT_DIR):
    timings.jsonl    one line per iteration: duration, compilations in that
                     iteration, hook overhead, cumulative JIT counters
                     (tracing/backend time, ops, guards, aborts, ...)
    jit_events.jsonl compile / trace_abort / trace_too_long events, each stamped
                     with the iteration it happened in. With JIT_HOOK_OPERATIONS=1
                     compile events also carry n_ops, n_guards, op_hist and the
                     Python functions present in the trace.
    jit_stats.json   JIT counters before/after, JIT default parameters, environment
    jit.log          (only if PYPYLOG is set by the caller)

Important:
    - Compile-hook duration is instrumentation overhead, NOT compilation time.
      It is recorded per event and per iteration so it can be subtracted.
    - Trace aborts and bridge compilations are NOT automatically deoptimizations.
    - With JIT_HOOK_OPERATIONS=1 and PYPYLOG the run is slower; do not use that
      pass for performance numbers.
"""

import os
import sys
import json
import time
import importlib.util
import types
from collections import Counter
from pathlib import Path

import pypyjit

try:  # optional: lets us write iteration markers into the PYPYLOG file
    from __pypy__ import debug_start, debug_print, debug_stop
except ImportError:
    debug_start = debug_print = debug_stop = None


# ==================================================
# 1. Environment and configuration
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

from dotenv import load_dotenv

load_dotenv(BASE_DIR / ".env")


BENCHMARK_NAME = os.getenv("BENCHMARK_NAME", "110.dynamic-html")
INPUT_SIZE = os.getenv("INPUT_SIZE")
ITERATIONS = int(os.getenv("ITERATIONS"))

RUNTIME_LABEL = os.getenv("RUNTIME_LABEL", "pypy")
# 1 = ask PyPy for the operation list of every compiled trace (slower hook)
HOOK_OPERATIONS = os.getenv("JIT_HOOK_OPERATIONS", "0") == "1"
# 1 = read the JIT counters after every iteration (outside the timed region)
SNAPSHOT_EACH_ITERATION = os.getenv("SNAPSHOT_EACH_ITERATION", "1") == "1"
# 1 = the interpreter runs with --jit off: do not call into pypyjit at all
# (get_stats_snapshot() segfaults when the JIT is disabled)
JIT_DISABLED = os.getenv("JIT_DISABLED", "0") == "1"

OUTPUT_DIR = Path(
    os.getenv("TRACE_OUTPUT_DIR", BASE_DIR / "results/pypy")
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TIMING_FILE = OUTPUT_DIR / "timings.jsonl"
EVENT_FILE = OUTPUT_DIR / "jit_events.jsonl"
STATS_FILE = OUTPUT_DIR / "jit_stats.json"


if ITERATIONS <= 0:
    raise ValueError("ITERATIONS must be greater than zero.")


# ==================================================
# 2. Reset output files
# ==================================================

TIMING_FILE.write_text("", encoding="utf-8")
EVENT_FILE.write_text("", encoding="utf-8")


# ==================================================
# 3. JIT event collector (registered BEFORE the SeBS modules are
#    imported, so JIT activity during setup is visible as iteration -1)
# ==================================================

# Events are buffered in memory during execution.
# This avoids writing to disk from inside JIT callbacks.

jit_events = []

benchmark_start_ns = time.perf_counter_ns()
current_iteration = -1          # -1 = setup, before the first handler call
compile_event_count = 0
hook_overhead_total_ns = 0


def record_event(data):
    """Append an event to the in-memory event buffer."""
    jit_events.append(data)


def stamp():
    now = time.perf_counter_ns()
    return {
        "timestamp_ns": now,
        "t_ms": (now - benchmark_start_ns) / 1e6,
        "iteration": current_iteration,
    }


def describe_code(code):
    """'name (file.py:line)' for a code object, or None."""
    try:
        return "%s (%s:%d)" % (
            code.co_name,
            os.path.basename(code.co_filename),
            code.co_firstlineno,
        )
    except Exception:
        return None


def describe_greenkey(greenkey):
    """Human readable description of a JIT green key."""
    try:
        if isinstance(greenkey, (tuple, list)) and greenkey:
            description = describe_code(greenkey[0])
            if description:
                return description
    except Exception:
        pass
    return repr(greenkey)[:120]


def summarise_operations(operations):
    """Operation histogram and Python functions present in a trace."""
    if not operations:
        return {}

    histogram = Counter()
    locations = []
    seen = set()

    for op in operations:
        if isinstance(op, pypyjit.DebugMergePoint):
            location = (
                describe_code(getattr(op, "pycode", None))
                or getattr(op, "bytecode_name", None)
            )
            if location and str(location) not in seen:
                seen.add(str(location))
                locations.append(str(location))
            continue
        name = getattr(op, "name", None)
        if name:
            histogram[name] += 1

    return {
        "n_ops": sum(histogram.values()),
        "n_guards": sum(
            v for k, v in histogram.items() if k.startswith("guard_")
        ),
        "op_hist": dict(histogram),
        "code_locations": locations[:50],
    }


def compile_hook(info):
    """
    Called when PyPy compiles a loop or bridge.

    info.type can be "loop", "bridge" or "entry bridge".

    The callback duration (hook_overhead_ns) measures instrumentation
    overhead, not the time spent compiling machine code.
    """

    global compile_event_count, hook_overhead_total_ns

    hook_start_ns = time.perf_counter_ns()
    compile_event_count += 1

    record = {"event": "compile", **stamp(), "benchmark": BENCHMARK_NAME}

    errors = {}

    def field(key, fn, default=None):
        """Capture one field; a failure only loses that field."""
        try:
            return fn()
        except Exception as exc:
            errors[key] = "%s: %s" % (type(exc).__name__, exc)
            return default

    try:
        greenkey = field("greenkey", lambda: getattr(info, "greenkey", None))
        record["compilation_type"] = field(
            "type", lambda: getattr(info, "type", "unknown"), "unknown")
        record["jitdriver"] = field(
            "jitdriver", lambda: getattr(info, "jitdriver_name", None))
        record["loop_no"] = field(
            "loop_no", lambda: getattr(info, "loop_no", None))
        record["bridge_no"] = field(
            "bridge_no", lambda: getattr(info, "bridge_no", None))
        record["code"] = field("code", lambda: describe_greenkey(greenkey))
        record["greenkey"] = field("greenkey_repr", lambda: repr(greenkey)[:200])
        record["asm_size"] = field(
            "asm_size", lambda: getattr(info, "asmlen", None))
        record["asm_address"] = field(
            "asm_address", lambda: getattr(info, "asmaddr", None))
        if HOOK_OPERATIONS:
            record.update(field(
                "operations",
                lambda: summarise_operations(getattr(info, "operations", None)),
                {},
            ))

    except Exception as exc:
        errors["hook"] = "%s: %s" % (type(exc).__name__, exc)

    finally:
        if errors:
            record["hook_errors"] = errors
        overhead_ns = time.perf_counter_ns() - hook_start_ns
        hook_overhead_total_ns += overhead_ns
        record["hook_overhead_ns"] = overhead_ns
        record_event(record)


def abort_hook(jitdriver_name, greenkey, reason, oplist):
    """
    Called when PyPy aborts tracing.

    A trace abort does not necessarily mean that execution
    deoptimized from already compiled machine code.
    """

    try:
        n_ops = len(oplist) if oplist is not None else None
    except Exception:
        n_ops = None

    record_event({
        "event": "trace_abort",
        **stamp(),
        "benchmark": BENCHMARK_NAME,
        "jitdriver": jitdriver_name,
        "code": describe_greenkey(greenkey),
        "greenkey": repr(greenkey)[:200],
        "reason": str(reason),
        "n_ops": n_ops,
    })


def trace_too_long_hook(jitdriver_name, greenkey):
    """Called when PyPy aborts tracing because a trace is too long."""

    record_event({
        "event": "trace_too_long",
        **stamp(),
        "benchmark": BENCHMARK_NAME,
        "jitdriver": jitdriver_name,
        "code": describe_greenkey(greenkey),
        "greenkey": repr(greenkey)[:200],
    })


# Register PyPy JIT hooks.

if not JIT_DISABLED:
    pypyjit.set_compile_hook(compile_hook, operations=HOOK_OPERATIONS)

    pypyjit.set_abort_hook(abort_hook)

    if hasattr(pypyjit, "set_trace_too_long_hook"):
        pypyjit.set_trace_too_long_hook(trace_too_long_hook)


def mark_iteration(i):
    """Write an iteration marker into the PYPYLOG file (if enabled)."""
    if debug_start is None:
        return
    try:
        debug_start("sebs-iter")
        debug_print("iteration", i)
        debug_stop("sebs-iter")
    except Exception:
        pass


# ==================================================
# 4. Import SeBS modules
# ==================================================

PACKAGE_NAME = "_sebs_benchmark"
SEBS_REPO_DIR = Path(
    os.getenv("SEBS_REPO_DIR", BASE_DIR.parent / "serverless-benchmarks")
).resolve()

benchmarks_dir = SEBS_REPO_DIR / "benchmarks"
if not benchmarks_dir.is_dir():
    raise FileNotFoundError(
        f"serverless-benchmarks repository not found: {SEBS_REPO_DIR}"
    )

benchmark_dirs = [
    path
    for path in benchmarks_dir.glob("*/*")
    if path.is_dir()
    and (
        path.name == BENCHMARK_NAME
        or path.name.endswith(f".{BENCHMARK_NAME}")
    )
]
if len(benchmark_dirs) != 1:
    raise FileNotFoundError(
        f"Expected one SeBS benchmark matching {BENCHMARK_NAME!r} "
        f"under {benchmarks_dir}, found {len(benchmark_dirs)}"
    )

benchmark_dir = benchmark_dirs[0].resolve()
python_dir = benchmark_dir / "python"
input_file = benchmark_dir / "input.py"
function_file = python_dir / "function.py"
storage_dir = SEBS_REPO_DIR / "benchmarks/wrappers/local/python"
benchmark_data_dir = (
    SEBS_REPO_DIR
    / "benchmarks-data"
    / benchmark_dir.parent.name
    / benchmark_dir.name
)

for label, path in (
    ("input.py", input_file),
    ("Python function.py", function_file),
):
    if not path.is_file():
        raise FileNotFoundError(
            f"Real SeBS {label} not found: {path}"
        )


def load_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(
        module_name,
        file_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not create a module specification for {file_path}"
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


benchmark_package = types.ModuleType(PACKAGE_NAME)
benchmark_package.__path__ = [
    str(benchmark_dir),
    str(python_dir),
]
benchmark_package.__package__ = PACKAGE_NAME
sys.modules[PACKAGE_NAME] = benchmark_package

python_package = types.ModuleType(f"{PACKAGE_NAME}.python")
python_package.__path__ = [
    str(python_dir),
    str(storage_dir),
]
python_package.__package__ = f"{PACKAGE_NAME}.python"
sys.modules[f"{PACKAGE_NAME}.python"] = python_package

sebs_input = load_module(
    f"{PACKAGE_NAME}.input",
    input_file,
)

sebs_function = load_module(
    f"{PACKAGE_NAME}.python.function",
    function_file,
)


# ==================================================
# 5. Generate SeBS input
# ==================================================

event = sebs_input.generate_input(
    data_dir=(
        str(benchmark_data_dir)
        if benchmark_data_dir.is_dir()
        else None
    ),
    size=INPUT_SIZE,
    benchmarks_bucket=os.getenv(
        "SEBS_BUCKET", "benchmarks"
    ),
    input_paths=[],
    output_paths=[
        os.getenv("SEBS_OUTPUT_BUCKET", "output")
    ],
    upload_func=None,
    nosql_func=None,
)


print(f"Benchmark: {BENCHMARK_NAME}")
print(f"SeBS benchmark directory: {benchmark_dir}")
print(f"SeBS input file: {input_file}")
print(f"SeBS function file: {function_file}")
print(f"Runtime label: {RUNTIME_LABEL}")
print(f"Input size: {INPUT_SIZE}")
print(f"Iterations: {ITERATIONS}")
print(f"Hook operations: {HOOK_OPERATIONS}")
print(f"PYPYLOG: {os.getenv('PYPYLOG')}")
print(f"Output directory: {OUTPUT_DIR}")


# ==================================================
# 6. JIT statistics
# ==================================================

jit_stats_available = (
    hasattr(pypyjit, "get_stats_snapshot") and not JIT_DISABLED
)

# Not present in every PyPy build (e.g. Debian's 7.3.20); not needed for hooks.
# if JIT_DISABLED:
#     print("JIT_DISABLED=1: pypyjit hooks and statistics are not used.")
# elif hasattr(pypyjit, "enable_debug"):
#     try:
#         pypyjit.enable_debug()
#         print("PyPy JIT debug statistics enabled.")
#     except Exception as exc:
#         print("pypyjit.enable_debug() failed:", exc)
# else:
#     print("pypyjit.enable_debug() not available in this PyPy build.")


def json_safe(value):
    """Make nested dicts/tuples JSON friendly (non-scalar keys become repr)."""
    if isinstance(value, dict):
        return {
            key if key is None or isinstance(key, (str, int, float, bool)) else repr(key):
            json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def get_jit_snapshot(include_loop_run_times=True):
    """
    Snapshot of PyPy's internal JIT statistics.

    counters:       cumulative counts (ops, guards, aborts, compiled loops...)
    counter_times:  cumulative time spent tracing / in the backend
    loop_run_times: how often each compiled loop was run (only taken at the end)
    """

    if not jit_stats_available:
        return None

    try:
        snapshot = pypyjit.get_stats_snapshot()

        result = {
            "timestamp_ns": time.perf_counter_ns(),
            "counters": dict(snapshot.counters),
            "counter_times": dict(snapshot.counter_times),
        }
        if include_loop_run_times:
            result["loop_run_times"] = dict(snapshot.loop_run_times)

        return result

    except Exception as exc:
        return {
            "timestamp_ns": time.perf_counter_ns(),
            "error": str(exc),
        }


def snapshot_has_data(snapshot):
    if not snapshot or "counters" not in snapshot:
        return False
    return any(
        isinstance(v, (int, float)) and v
        for v in snapshot["counters"].values()
    )


# Capture statistics before benchmark execution.

jit_stats_before = get_jit_snapshot()


# ==================================================
# 7. Run benchmark
# ==================================================

benchmark_start_ns = time.perf_counter_ns()

with open(TIMING_FILE, "w", encoding="utf-8") as timing_file:

    for i in range(ITERATIONS):

        current_iteration = i
        mark_iteration(i)

        compilations_before = compile_event_count
        overhead_before = hook_overhead_total_ns

        start_ns = time.perf_counter_ns()

        try:
            result = sebs_function.handler(event)

            success = True
            error = None

        except Exception as exc:
            result = None
            success = False
            error = str(exc)

        end_ns = time.perf_counter_ns()

        duration_ns = end_ns - start_ns

        # Outside the timed region on purpose.
        snapshot = (
            get_jit_snapshot(include_loop_run_times=False)
            if SNAPSHOT_EACH_ITERATION else None
        )
        if snapshot is not None and "error" in snapshot:
            snapshot = None

        compilations_after = compile_event_count

        record = {
            "runtime": RUNTIME_LABEL,
            "benchmark": BENCHMARK_NAME,
            "input_size": INPUT_SIZE,
            "iteration": i,

            "start_ns": start_ns,
            "end_ns": end_ns,
            "duration_ns": duration_ns,

            "success": success,
            "error": error,

            "compilations_before": compilations_before,
            "compilations_after": compilations_after,
            "compiled_during_iteration": (
                compilations_after > compilations_before
            ),
            "compilations_during_iteration": (
                compilations_after - compilations_before
            ),

            # time spent inside our own compile hook during this iteration
            "hook_overhead_ns": hook_overhead_total_ns - overhead_before,

            # cumulative JIT counters at the END of this iteration
            "counters": snapshot["counters"] if snapshot else None,
            "counter_times": snapshot["counter_times"] if snapshot else None,
        }

        timing_file.write(
            json.dumps(json_safe(record), default=str) + "\n"
        )

        timing_file.flush()

        if not success:
            print(
                f"Iteration {i + 1}: FAILED - {error}"
            )

            raise RuntimeError(
                f"Benchmark failed at iteration {i}"
            )

        print(
            f"[{RUNTIME_LABEL}] Iteration {i + 1}/{ITERATIONS}: "
            f"{duration_ns / 1e6:.3f} ms "
            f"| Total compilations: {compile_event_count}"
        )


benchmark_end_ns = time.perf_counter_ns()


# ==================================================
# 8. Capture final JIT statistics
# ==================================================

jit_stats_after = get_jit_snapshot()

if jit_stats_available and not snapshot_has_data(jit_stats_after):
    print(
        "WARNING: get_stats_snapshot() returned only zero counters. "
        "Tracing/backend time plots will be skipped; use the jit-summary "
        "section of the PYPYLOG instead."
    )


# ==================================================
# 9. Save JIT events
# ==================================================

with open(EVENT_FILE, "w", encoding="utf-8") as event_file:

    for jit_event in jit_events:
        event_file.write(
            json.dumps(json_safe(jit_event), default=str) + "\n"
        )


# ==================================================
# 10. Save JIT statistics
# ==================================================

compilation_types = {}

abort_count = 0
trace_too_long_count = 0

for jit_event in jit_events:

    event_type = jit_event.get("event")

    if event_type == "compile":
        compilation_type = jit_event.get(
            "compilation_type", "unknown"
        )

        compilation_types[compilation_type] = (
            compilation_types.get(compilation_type, 0) + 1
        )

    elif event_type == "trace_abort":
        abort_count += 1

    elif event_type == "trace_too_long":
        trace_too_long_count += 1


stats_record = {
    "runtime": RUNTIME_LABEL,
    "benchmark": BENCHMARK_NAME,
    "input_size": INPUT_SIZE,
    "iterations": ITERATIONS,

    "benchmark_start_ns": benchmark_start_ns,
    "benchmark_end_ns": benchmark_end_ns,
    "benchmark_duration_ns": (
        benchmark_end_ns - benchmark_start_ns
    ),

    "jit_statistics_available": snapshot_has_data(jit_stats_after),

    # PyPy's default JIT parameters (threshold, trace_eagerness, ...).
    # These explain WHEN the JIT decides to compile.
    "jit_defaults": (
        {} if JIT_DISABLED else dict(getattr(pypyjit, "defaults", {}) or {})
    ),

    "environment": {
        "python": sys.version,
        "pypy_version_info": str(getattr(sys, "pypy_version_info", None)),
        "PYPYLOG": os.getenv("PYPYLOG"),
        "hook_operations": HOOK_OPERATIONS,
        "snapshot_each_iteration": SNAPSHOT_EACH_ITERATION,
    },

    "compilation_summary": {
        "total_compilations": compile_event_count,
        "compilation_types": compilation_types,
        "trace_aborts": abort_count,
        "trace_too_long": trace_too_long_count,
        "total_hook_overhead_ns": hook_overhead_total_ns,
    },

    "jit_snapshot_before": jit_stats_before,
    "jit_snapshot_after": jit_stats_after,

    "measurement_notes": {
        "compile_hook_overhead": (
            "Time spent executing the Python compile callback; "
            "not JIT compilation duration."
        ),
        "compilation_time": (
            "Aggregate tracing/backend time is in counter_times "
            "(per-iteration cumulative values are in timings.jsonl)."
        ),
        "deoptimization": (
            "Trace aborts and bridge compilations are not "
            "direct deoptimization counts."
        ),
        "optimization_details": (
            "Inspect the PYPYLOG jit-log-opt output for "
            "optimized traces and jit-log-noopt for "
            "unoptimized traces."
        ),
    },
}


with open(STATS_FILE, "w", encoding="utf-8") as stats_file:
    json.dump(
        json_safe(stats_record),
        stats_file,
        indent=2,
        default=str
    )


# ==================================================
# 11. Final summary
# ==================================================

print(f"\n{RUNTIME_LABEL} profiling completed.")

print("\nCompilation summary:")

for compilation_type, count in sorted(
    compilation_types.items()
):
    print(f"  {compilation_type}: {count}")

print(f"  Total compilations: {compile_event_count}")
print(f"  Trace aborts: {abort_count}")
print(f"  Trace too long: {trace_too_long_count}")

print("\nOutput files:")
print(f"  Timings:    {TIMING_FILE}")
print(f"  JIT events: {EVENT_FILE}")
print(f"  JIT stats:  {STATS_FILE}")