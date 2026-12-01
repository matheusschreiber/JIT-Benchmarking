#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEBS_REPO_DIR="${SEBS_REPO_DIR:-${SCRIPT_DIR}/../serverless-benchmarks}"

PYPY_VENV="${SCRIPT_DIR}/venv-pypy"
PYPY_BIN="${PYPY_VENV}/bin/pypy3"

RESULTS_DIR="${SCRIPT_DIR}/results"
JIT_DIR="${RESULTS_DIR}/pypy-jit"            # JIT on, light hooks (timings)
NOJIT_DIR="${RESULTS_DIR}/pypy-nojit"        # JIT off (baseline)
DETAILED_DIR="${RESULTS_DIR}/pypy-detailed"  # JIT on, operations hook + PYPYLOG
PLOTS_DIR="${RESULTS_DIR}/plots"

# Load benchmark and MinIO configuration.
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
    set -a
    source "${SCRIPT_DIR}/.env"
    set +a
fi
BENCHMARK_NAME="${BENCHMARK_NAME:-110.dynamic-html}"
export BENCHMARK_NAME SEBS_REPO_DIR

if [[ ! -d "${SEBS_REPO_DIR}/benchmarks" ]]; then
    echo "serverless-benchmarks repository not found: ${SEBS_REPO_DIR}" >&2
    exit 1
fi

benchmark_dirs=()
for candidate in "${SEBS_REPO_DIR}"/benchmarks/*/*; do
    [[ -d "${candidate}" ]] || continue
    name="${candidate##*/}"
    if [[ "${name}" == "${BENCHMARK_NAME}" || "${name}" == *."${BENCHMARK_NAME}" ]]; then
        benchmark_dirs+=("${candidate}")
    fi
done

if ((${#benchmark_dirs[@]} != 1)); then
    echo "Expected one SeBS benchmark matching '${BENCHMARK_NAME}' under ${SEBS_REPO_DIR}/benchmarks; found ${#benchmark_dirs[@]}" >&2
    exit 1
fi

BENCHMARK_DIR="${benchmark_dirs[0]}"
PYTHON_DIR="${BENCHMARK_DIR}/python"
if [[ ! -f "${BENCHMARK_DIR}/input.py" || ! -f "${PYTHON_DIR}/function.py" ]]; then
    echo "SeBS input.py or Python function.py not found for ${BENCHMARK_NAME}: ${BENCHMARK_DIR}" >&2
    exit 1
fi

# Check PyPy environment.
if [[ ! -x "${PYPY_BIN}" ]]; then
    echo "PyPy interpreter not found: ${PYPY_BIN}"
    exit 1
fi

mkdir -p "${JIT_DIR}" "${NOJIT_DIR}" "${DETAILED_DIR}" "${PLOTS_DIR}"

# Activate PyPy environment.
source "${PYPY_VENV}/bin/activate"

if [[ -f "${PYTHON_DIR}/requirements.txt" ]]; then
    pip install -r "${PYTHON_DIR}/requirements.txt"
fi

echo "PyPy: $(${PYPY_BIN} --version 2>&1)"

# PYPYLOG is set only for the detailed pass (it slows the run down), so it must
# not leak into the other passes: unset it in case it is exported in the shell.
unset PYPYLOG

echo "===== Pass 1/3: JIT on, light hooks (timings) ====="
TRACE_OUTPUT_DIR="${JIT_DIR}" RUNTIME_LABEL="pypy-jit" JIT_HOOK_OPERATIONS=0 \
    "${PYPY_BIN}" "${SCRIPT_DIR}/tracing_pypy.py"

echo "===== Pass 2/3: JIT off (baseline) ====="
TRACE_OUTPUT_DIR="${NOJIT_DIR}" RUNTIME_LABEL="pypy-nojit" JIT_HOOK_OPERATIONS=0 JIT_DISABLED=1 \
    "${PYPY_BIN}" --jit off "${SCRIPT_DIR}/tracing_pypy.py"

echo "===== Pass 3/3: JIT on, detailed (operations hook + PYPYLOG) ====="
# sebs-iter: iteration markers; jit-log-noopt/opt: traces before/after optimisation;
# jit-backend-counts: how often each loop/bridge ran; jit-summary: totals at exit.
TRACE_OUTPUT_DIR="${DETAILED_DIR}" RUNTIME_LABEL="pypy-detailed" JIT_HOOK_OPERATIONS=1 \
PYPYLOG="sebs-iter,jit-log-noopt,jit-log-opt,jit-backend-counts,jit-summary:${DETAILED_DIR}/jit.log" \
    "${PYPY_BIN}" "${SCRIPT_DIR}/tracing_pypy.py"

deactivate

echo "===== Generating PyPy JIT plots ====="

python3 "${SCRIPT_DIR}/plotting.py" \
    --jit "${JIT_DIR}" \
    --nojit "${NOJIT_DIR}" \
    --detailed "${DETAILED_DIR}" \
    --output "${PLOTS_DIR}"

echo "===== Experiment complete ====="
echo "Timings (JIT on):   ${JIT_DIR}"
echo "Baseline (JIT off): ${NOJIT_DIR}"
echo "Detailed + jit.log: ${DETAILED_DIR}"
echo "Plots and summary:  ${PLOTS_DIR}"