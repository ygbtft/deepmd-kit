# DeePMD-kit v3 Architecture-Aware Performance Optimization

**Course**: Computer Organization and Architecture (Sichuan University, School of Cyber Science and Engineering)  
**Upstream Base**: `deepmodeling/deepmd-kit` @ `9ae748f204e05bc5c7336667c441e8724e4c70a7` (`v3.2.2.dev20+g9ae748f20`)  
**Hardware Platform**: AMD Ryzen 9 7945HX (Zen 4, 16c/32t, Dual CCD, 64 MiB L3, AVX-512) + NVIDIA RTX 4060 Laptop GPU (`sm_89`, 24 SM, 32 MiB L2, 8 GiB GDDR6)

## Three Independent, Upstream-Ready Optimization Branches

1. **`perf/nlist-distinguish-types-gather` (`c760a10a`)**  
   Eliminates an $O(N_{\text{loc}} \cdot N_{\text{all}})$ `atype` tiling allocation across all 4 backends (`pt`, `dpmodel`, `pd`, `jax`) in `nlist_distinguish_types` by replacing it with a flattened $O(N_{\text{loc}} \cdot N_{\text{nei}})$ gather.
   - 5,184-atom GPU FP32 inference (`vesin`): **434.98 ms → 21.31 ms (20.41× faster)**, peak VRAM **5,980 MB → 336 MB (17.8× smaller)**; unlocks **12,288–24,000 atoms** on an 8 GB GPU.

2. **`perf/tabulate-cpu-gpu-kernels` (`9530d8cb`)**  
   Optimizes `source/lib/src/tabulate.cc` and `source/lib/src/gpu/tabulate.cu`:
   - **CPU**: zero-delta skip in `extrapolated_polynomial5`, per-atom first-touch zeroing inside OpenMP loop, compile-time `ENABLE_SE_ATTEN`, portable register-tiled (`V=8/4`) monomial SIMD evaluation with exact Horner tail fallback, register accumulation for `dy_dem`/`dy_dem_x`. Achieves **2.03×–2.52×** speedup on portable SSE2 and **2.70×–2.86×** with AVX2/AVX-512.
   - **CUDA**: zero-delta skip in forward (**1.58×–1.63×** FP64 forward), Horner-Briot-Ruffini simultaneous $p(x)/p'(x)$ evaluation in backward (9 FMAs vs 14 FP ops, zero extra power registers; **1.27×–1.28×** FP64 backward), compile-time `ENABLE_SE_ATTEN`, `__ldg` loads, and warp-parallel `__ballot_sync`/`__ffs` sentinel scan. Zero regressions across all 28 measured kernels.

3. **`perf/vesin-deduplicate-ghosts` (`05f6c043`)**  
   Deduplicates periodic `(j, sx, sy, sz)` ghost atoms in `deepmd/pt_expt/utils/vesin_neighbor_list.py` via 1D bit-packed `int64` keys (with automatic 2D fallback for extreme shift magnitudes) while preserving exact autograd gradients for forces and box virials.
   - Reduces ghost atoms by **8.2×–17.2×** (`421,996 → 24,494` at 24k atoms) and speeds up unmodified upstream `.pt2` models by **6.98×** at 5,184 atoms (unlocking 12,288 atoms from OOM).

## Combined End-to-End Result (RTX 4060 8 GB, Water `se_e2_a`)

- **Peak throughput (`12,288` atoms, FP32 compressed + TF32 + Opt1+Opt2+Opt3)**: **287.7 katom·step/s** (`3.476 μs/atom`, `42.72 ms`, `723 MB` VRAM) — **592.1×** per-atom speedup over 1-core CPU FP64 uncompressed baseline (`2,058.2 μs/atom`).
- **24,000 atoms**: `91.65 ms` (`3.819 μs/atom`, `261.9 katom·step/s`, `1,383 MB` VRAM).
- **Accuracy verification (`dp --pt test` on `examples/water/data/data_3`, `-n 40`)**: FP64 Energy RMSE/atom `3.231642 meV/atom`, Force RMSE `0.2672358 eV/Å` — **identical to 7 significant digits** vs upstream baseline (`|dE/at| = 0.00e+00`, `max|dF| = 1.33e-15`).

## Quick Reproduction

```bash
# 1. Run all Python & C++ verification tests
bash course_project/run_tests.sh

# 2. Rebuild C++/CUDA kernels incrementally and run benchmarks
bash course_project/reproduce.sh
```
