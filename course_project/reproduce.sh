#!/usr/bin/env bash
# End-to-end build, test, and benchmark reproduction entry point.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOCS_SCRIPTS="${DOCS_SCRIPTS:-/mnt/d/cxdownload/计组/课程项目/deepmd-kit-docs/scripts}"
OUT_DIR="${OUT_DIR:-/tmp/deepmd_repro_logs}"
mkdir -p "$OUT_DIR"

cd "$ROOT"
if [ -d build_cu126 ]; then
  echo "=== [1/4] Incremental C++/CUDA rebuild & install ==="
  cmake --build build_cu126 -j4
  SITE_PKG=$(python -c "import site; print(site.getsitepackages()[0])")
  cmake --install build_cu126 --prefix "$SITE_PKG"
fi

echo "=== [2/4] Running full C++ & Python verification test suite ==="
bash course_project/run_tests.sh

echo "=== [3/4] Running tabulate_fusion_se_a kernel microbenchmark ==="
python "$DOCS_SCRIPTS/exp3_tabulate_op_bench.py" \
  --tag repro_opt123 \
  --out "$OUT_DIR/tabulate_op_repro.json"

echo "=== [4/4] Running combined end-to-end scaling, profiler & parity suite ==="
python "$DOCS_SCRIPTS/exp6_combined_final_benchmark.py" \
  --out "$OUT_DIR/combined_final_repro.json"

echo "Reproduction completed! Logs written to $OUT_DIR"
