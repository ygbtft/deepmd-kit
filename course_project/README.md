# DeePMD-kit v3 Architecture-Aware Performance Optimization

**Course**: Computer Organization and Architecture (Sichuan University, School of Cyber Science and Engineering)  
**Author**: Independent Project (`zhq`, GitHub: [`ygbtft`](https://github.com/ygbtft))  
**Core Code Fork**: <https://github.com/ygbtft/deepmd-kit>  
**Docs, Logs, Figures, Report & Slides Repo**: <https://github.com/ygbtft/deepmd-kit-docs>  
**Upstream Base**: [`deepmodeling/deepmd-kit`](https://github.com/deepmodeling/deepmd-kit) @ `9ae748f200b718681475da38aea924f68ffd03ab` (`v3.2.2.dev20+g9ae748f20`, LGPL-3.0)  
**Hardware Platform**: AMD Ryzen 9 7945HX (Zen 4, 16c/32t, Dual CCD, 64 MiB L3, AVX-512) + NVIDIA RTX 4060 Laptop GPU (`sm_89`, 24 SM, 32 MiB L2, 8 GiB GDDR6)

## Branch Map (Upstream-Fork Workflow)

| Branch | Scope | Purpose & Upstream PR Link |
| :--- | :--- | :--- |
| `master` | Upstream mirror (`9ae748f2`) | Clean upstream baseline mirror (untouched) |
| `perf/nlist-distinguish-types-gather` (`c760a10a`) | Independent PR #1 | [Compare & PR #1](https://github.com/deepmodeling/deepmd-kit/compare/master...ygbtft:deepmd-kit:perf/nlist-distinguish-types-gather) — Eliminate $O(N_{\text{loc}} \cdot N_{\text{all}})$ `atype` tiling across all 4 backends (`pt`/`dpmodel`/`pd`/`jax`) |
| `perf/vesin-deduplicate-ghosts` (`05f6c043`) | Independent PR #2 | [Compare & PR #2](https://github.com/deepmodeling/deepmd-kit/compare/master...ygbtft:deepmd-kit:perf/vesin-deduplicate-ghosts) — 63-bit packed periodic ghost deduplication in `VesinNeighborList` |
| `perf/tabulate-cpu-gpu-kernels` (`9530d8cb`) | Independent PR #3 | [Compare & PR #3](https://github.com/deepmodeling/deepmd-kit/compare/master...ygbtft:deepmd-kit:perf/tabulate-cpu-gpu-kernels) — CPU SIMD SoA tiling & CUDA Horner-Briot-Ruffini / zero-delta kernels |
| `course-project` (this branch) | Combined integration | Zero-conflict merge of Opt1 + Opt2 + Opt3 plus reproducible test & benchmark harness (`course_project/`) |

## Three Independent, Upstream-Ready Optimizations

1. **`perf/nlist-distinguish-types-gather` (`c760a10a`)**  
   Eliminates an $O(N_{\text{loc}} \cdot N_{\text{all}})$ `atype` tiling allocation across all 4 backends (`pt`, `dpmodel`, `pd`, `jax`) in `nlist_distinguish_types` by replacing it with a flattened $O(N_{\text{loc}} \cdot N_{\text{nei}})$ gather.
   - 5,184-atom GPU FP32 inference (`vesin`): **434.98 ms → 21.31 ms (20.41× faster)**, peak VRAM **5,980 MB → 336 MB (17.8× smaller)**; unlocks **12,288–24,000 atoms** on an 8 GB GPU.

2. **`perf/tabulate-cpu-gpu-kernels` (`9530d8cb`)**  
   Optimizes `source/lib/src/tabulate.cc` and `source/lib/src/gpu/tabulate.cu`:
   - **CPU**: zero-delta skip in `extrapolated_polynomial5`, per-atom first-touch zeroing inside OpenMP loop, compile-time `ENABLE_SE_ATTEN`, portable register-tiled (`V=8/4`) monomial SIMD evaluation with exact Horner tail fallback, register accumulation for `dy_dem`/`dy_dem_x`. Achieves **2.03×–2.52×** speedup on portable SSE2 and **2.70×–2.86×** with AVX2/AVX-512.
   - **CUDA**: zero-delta skip in forward (**1.58×–1.63×** FP64 forward), Horner-Briot-Ruffini simultaneous $p(x)/p'(x)$ evaluation in backward (9 FMAs vs 14 FP ops, zero extra power registers; **1.27×–1.28×** FP64 backward), compile-time `ENABLE_SE_ATTEN`, `__ldg` loads, and warp-parallel `__ballot_sync`/`__ffs` sentinel scan. **28/28 kernels faster, zero regressions**.

3. **`perf/vesin-deduplicate-ghosts` (`05f6c043`)**  
   Deduplicates periodic `(j, sx, sy, sz)` ghost atoms in `deepmd/pt_expt/utils/vesin_neighbor_list.py` via 1D 63-bit bit-packed `int64` keys (with automatic 2D fallback for extreme shift magnitudes) while preserving exact autograd gradients for forces and box virials.
   - Reduces ghost atoms by **8.2×–17.2×** (`421,996 → 24,494` at 24k atoms) and speeds up unmodified upstream `.pt2` models by **6.98×** at 5,184 atoms (unlocking 12,288 atoms from OOM).

## Combined End-to-End Result (RTX 4060 8 GB, Water `se_e2_a`)

- **Peak throughput (`12,288` atoms, FP32 compressed + TF32 + Opt1+Opt2+Opt3)**: **287.7 katom·step/s** (`3.476 μs/atom`, `42.72 ms`, `723.1 MB` VRAM) — **592.1×** per-atom speedup over 1-core CPU FP64 uncompressed baseline (`2,058.13 μs/atom`).
- **24,000 atoms**: `91.65 ms` (`3.819 μs/atom`, `261.9 katom·step/s`, `1,383.1 MB` VRAM).
- **Pure CPU (1,536 atoms, 8c single CCD `close`)**: `fp32_comp` **13.17×** (`608.32 → 46.20 ms`), `fp64_comp` **8.49×** (`625.17 → 73.68 ms`).
- **Accuracy verification (`dp --pt test` on `examples/water/data/data_3`, `-n 40`)**: FP64 Energy RMSE/atom `3.231642 meV/atom`, Force RMSE `0.2672358 eV/Å` — **identical to 7 significant digits** vs upstream baseline (`|ΔE/at| = 0.00e+00`, `max|ΔF| = 1.33e-15`).

## Quick Reproduction

```bash
# 1. Run all Python (pytest + ruff) & C++ (5 CPU+CUDA GoogleTest suites) tests
bash course_project/run_tests.sh

# 2. Rebuild C++/CUDA kernels incrementally and run benchmarks
bash course_project/reproduce.sh
```

Full profiling logs, Roofline benchmarks, 6 publication-grade 300-DPI figures, the 8-page PDF project report, 12-slide defense PPTX, and ready-to-submit upstream PR descriptions are archived in [**ygbtft/deepmd-kit-docs**](https://github.com/ygbtft/deepmd-kit-docs).
