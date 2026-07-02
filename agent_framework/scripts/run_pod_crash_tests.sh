#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGENT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SAMPLE_SIZE="${SAMPLE_SIZE:-3}"

cd "${AGENT_ROOT}"

"${PYTHON_BIN}" scripts/run_symptom_category_tests.py \
  --fault-type startup \
  --root-causes volume_mount_permission_denied \
  --sample-size "${SAMPLE_SIZE}" \
  "$@"

"${PYTHON_BIN}" scripts/run_symptom_category_tests.py \
  --fault-type runtime \
  --root-causes liveness_probe_incorrect_port,liveness_probe_incorrect_protocol,liveness_probe_incorrect_timing \
  --sample-size "${SAMPLE_SIZE}" \
  "$@"

"${PYTHON_BIN}" scripts/run_symptom_category_tests.py \
  --fault-type codedefect \
  --root-causes code_missing_parameter,code_wrong_argument_order \
  --sample-size "${SAMPLE_SIZE}" \
  "$@"
