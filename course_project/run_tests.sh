#!/usr/bin/env bash
# Run all unit tests covering Opt1 (nlist), Opt2 (tabulate CPU+CUDA), and Opt3 (vesin ghosts).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [1/3] Ruff format & lint check ==="
ruff check \
  deepmd/pt/utils/nlist.py \
  deepmd/dpmodel/utils/nlist.py \
  deepmd/pd/utils/nlist.py \
  deepmd/jax/jax2tf/nlist.py \
  deepmd/pt_expt/utils/vesin_neighbor_list.py \
  source/tests/common/dpmodel/test_nlist.py \
  source/tests/pt/model/test_nlist.py \
  source/tests/pt_expt/utils/test_neighbor_list.py

echo "=== [2/3] Python pytest suites (Opt1 + Opt2 + Opt3) ==="
pytest -v -k "not test_ase and not self_built and not se_e3_tebd and not se_zm and not SeZM" \
  source/tests/common/dpmodel/test_nlist.py \
  source/tests/pt/model/test_nlist.py \
  source/tests/pt/test_tabulate_fusion_se_a.py \
  source/tests/pt/test_tabulate_fusion_se_r.py \
  source/tests/pt/test_tabulate_fusion_se_t.py \
  source/tests/pt/test_tabulate_fusion_se_t_tebd.py \
  source/tests/pt/test_tabulate_fusion_se_atten.py \
  source/tests/pt/test_model_compression_se_a.py \
  source/tests/pt_expt/model/test_model_compression.py \
  source/tests/pt_expt/utils/test_neighbor_list.py \
  source/tests/pt_expt/utils/test_vesin_graph_builder.py \
  source/tests/common/dpmodel/test_apply_pair_exclusion_nlist.py

echo "=== [3/3] C++ GoogleTest suites (CPU + CUDA tabulate) ==="
DP_LIB=$(python -c "import deepmd.env as e; print(e.SHARED_LIB_DIR)")
CONDA_BASE="${CONDA_PREFIX:-/home/zhq/miniconda3/envs/dp3-pt}"
GTEST_INC="$CONDA_BASE/include"
GTEST_LIB="$CONDA_BASE/lib"
CUDA_INC="$CONDA_BASE/targets/x86_64-linux/include"
CUDA_LIB="$CONDA_BASE/targets/x86_64-linux/lib"
CXX="${CXX:-x86_64-conda-linux-gnu-g++}"
mkdir -p /tmp/dp_course_gtest

for tf in \
  source/lib/tests/test_tabulate_extrapolate.cc \
  source/lib/tests/test_tabulate_se_a.cc \
  source/lib/tests/test_tabulate_se_r.cc \
  source/lib/tests/test_tabulate_se_t.cc \
  source/lib/tests/test_tabulate_se_t_tebd.cc; do
  base=$(basename "$tf" .cc)
  echo "--- Building & running $base ---"
  "$CXX" -std=c++17 -O2 -DGOOGLE_CUDA \
    -Isource/lib/include -Isource/lib/tests -I"$GTEST_INC" -I"$CUDA_INC" \
    "$tf" \
    -L"$DP_LIB" -L"$GTEST_LIB" -L"$CUDA_LIB" \
    -Wl,-rpath,"$DP_LIB:$GTEST_LIB:$CUDA_LIB" \
    -ldeepmd -ldeepmd_op_cuda -lcudart -lgtest -lgtest_main -lpthread \
    -o "/tmp/dp_course_gtest/$base"
  "/tmp/dp_course_gtest/$base"
done

echo "ALL COURSE PROJECT TESTS PASSED!"
