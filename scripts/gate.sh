#!/usr/bin/env bash
# Run every check of a milestone and of the earlier ones, from a clean clone.
#   scripts/gate.sh M2..M7
# Format, lint, type and full test checks run once at the end. M7 covers everything.
# Exits non-zero on the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."

run() { echo "\$ $*"; "$@"; }

gate_M2() {
  export UV_LOCKED=1
  run uv sync --locked --all-extras
  run uv run python -c "import robosuite,mujoco; assert (robosuite.__version__,mujoco.__version__)==('1.5.2','3.3.0')"
  run uv run pytest tests/gates/test_env_smoke.py -v
  run uv run pytest tests/gates/test_regime_reset.py -v
  run uv run python .pipeline/measure/contact_friction.py
  run uv run pytest tests/gates/test_contact_friction.py -v
}
gate_M3() {
  run uv run pytest tests/test_proposer.py tests/test_outcome.py tests/test_executor.py \
    tests/test_m3_selection.py -v
  run uv run python .pipeline/measure/m3_sweep.py --config configs/m3_sweep.toml --verify
  run uv run python .pipeline/measure/m3_gate.py --verify
  run uv run pytest tests/gates/test_candidate_contrast.py -v
}
gate_M4() {
  echo "\$ diff design SQL block against schema.sql"
  awk '/^```sql$/ {on=1; next} /^```$/ {on=0} on' docs/design.md |
    git diff --no-index --exit-code - src/episodic_memory/storage/schema.sql
  run uv run pytest tests/test_leakage.py tests/test_core_imports.py -v
  run uv run pytest tests/test_encoder.py -v
  run uv run pytest tests/test_storage.py tests/contract -v
  run uv run pytest tests/test_retrieval.py -v
  run uv run pytest tests/test_evidence_budget.py -v
  run uv run pytest tests/test_critic.py -v
  run uv run pytest tests/test_api.py -v
}
gate_M5() {
  run uv run pytest tests/test_context.py -v
  run uv run pytest tests/test_calibration.py -v
  run uv run pytest tests/test_end_to_end.py -v
  run cat artifacts/m5/end_to_end.json
}
gate_M6() {
  local config=configs/eval_final.toml
  run uv run pytest tests/test_metrics.py tests/test_bandwidth.py -v
  run uv run pytest tests/test_evidence_store.py tests/test_ablations.py -v
  run uv run pytest tests/test_evaluation.py tests/test_report.py -v
  run uv run python -m episodic_memory.evaluation.bandwidth --config "$config" --verify
  run uv run python scripts/verify_exports.py
  run uv run python -m episodic_memory.evaluation.report --check
}
gate_M7() {
  local wheel=dist/episodic_memory-0.1.0-py3-none-any.whl
  run uv build
  run uv run pytest tests/test_package.py tests/test_examples.py -v
  run uv run mypy examples
  run uv run python examples/lift_demo.py --config configs/demo.toml
  run uv run python examples/custom_policy.py
  run env -u UV_LOCKED uv run --isolated --no-project --python 3.11 \
    --with numpy==1.26.4 --with "$wheel" python -I examples/custom_policy.py
}

quality() {
  run uv run ruff format --check
  run uv run ruff check
  run uv run mypy
  run uv run pytest
}

target=${1:-}
case "$target" in
  M[2-7]) ;;
  *) echo "usage: scripts/gate.sh M2..M7" >&2; exit 2 ;;
esac

for m in M2 M3 M4 M5 M6 M7; do
  echo "== $m"
  "gate_$m"
  if [ "$m" = "$target" ]; then break; fi
done
echo "== quality"
quality
echo "PASS: $target"
