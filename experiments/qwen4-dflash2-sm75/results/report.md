# Qwen4-35B-A3B DFlash2 vs MTP & 8 GiB SM75 Optimization Report

Date: 2026-12-26

## Hardware & Engine

- GPU: RTX 2070 Super Mobile 8 GiB (Turing SM75, PCIe Gen3 x16, 115 W TDP)
- CPU: Intel Core i7-10750H (6C/12T, AVX-2)
- RAM: 32 GiB
- OS: Microsoft Windows 11 Home Single Language `10.0.26300` (Build `26300`), NVIDIA driver `621.47`
- Engines tested:
  - Stock Strata `0.1.79` (commit `bda530469671`, CUDA `13.0`, archs `75/86/89/120`, 236.9 MB)
  - Custom patched Strata `0.2.40-sm75-v2` (CLI `0.1.92`, base commit `715c2c3`, CUDA `13.0`, `75-real`, 59.0 MiB, patch: [sm75_avx2_qwen4_v2.patch](../patches/sm75_avx2_qwen4_v2.patch))
- Target model: `Qwen4-35B-A3B-UD-IQ4_XS` (`trunk40.gguf`, 18.55 GiB + Unsloth PLE shard 10.73 GiB)
- Vision projector: `mmproj-BF16.gguf` (861 MiB, BF16 required by `strata-vision`)
- Data file: [summary.json](summary.json)

> [!IMPORTANT]
> **Windows Power Plan:** Switching Windows Power Plan from **Balanced** to **High Performance** (`powercfg /setactive SCHEME_MIN`) is mandatory on Windows laptops/desktops to avoid CPU clock throttling during MoE expert execution (`83.2-83.7 tok/s` Balanced -> `97.5-97.7 tok/s` High Performance, **+17%**).

> [!NOTE]
> **Desktop OS Overhead & Server Caveat:** All measurements were collected inside a live desktop OS (`Windows 11 Home 10.0.26300`, Build `26300`). In this environment, **~8 GiB of host RAM** was already occupied by the OS and background services (`24.27 GiB` free at clean idle out of `31.84 GiB`), **~0.7 GiB (`675 MiB`) of VRAM** remained continuously used by the desktop/OS, and the OS/driver did not allow exceeding **~7.6 GiB usable VRAM** (`7229 MiB` free at idle out of `8192 MiB`). In a headless server environment (such as a Linux server without desktop overhead), noticeably more RAM and VRAM would be available, leaving substantial headroom for larger expert caches and less contention. However, **server tests were not performed**, so claiming a large server speedup would be an unverified assumption rather than a measured fact; it is simply a hypothesis consistent with common sense.

> [!IMPORTANT]
> **Hardware-Specific Tuning:** Every patch, warp-row table, worker count, and environment flag in this report was tuned and measured specifically for this laptop configuration (`RTX 2070 Super Mobile 8 GiB` Turing SM75, `Intel Core i7-10750H` 6C/12T AVX-2, dual-channel DDR4-2933). Using a CPU or GPU of a different microarchitecture (e.g., Zen 3/4/5, AVX-512, Ampere, Ada, Blackwell, or AMD/Intel GPUs) may yield different trade-offs and require additional tuning.

## Workload Suite

Five deterministic (`temperature: 0`) tasks plus CPU vision check:

- `ru_prose`: Russian technical explanation (260 tokens, thinking off)
- `py_code`: Python `LRUCache` with `OrderedDict` and assertions (320-650 tokens, thinking off)
- `math_reason`: Two-train meeting problem (420-900 tokens, `reasoning_effort: high`, exact check `16:33:53` and `166.67 km`)
- `copy_edit`: Verbatim Python class edit adding `peek(self)` and type hints (320 tokens, thinking off)
- `long_ru`: ~8K-9.5K token TypeScript/Russian prompt analysis (260 tokens, thinking off)
- `vision_cpu`: UI screenshot OCR, layout, and color description in Russian (`max_tokens: 512`, `gpu: false`)

## DFlash2 Packs

Packed from `RadixArk/Qwen4-35B-A3B-Dflash2` (revision `e2d573467f835d61d460885e34eb2b0fdd52f187`, Apache-2.0) using `dflash2_pack.py`:

| Pack | Bytes | SHA-256 | Matches pin |
| --- | ---: | --- | --- |
| `qwen4-35b-a3b-dflash2.q4_0.pack` | `405,419,008` | `b7db0283da0ac68ee28a338876ca71216af285f958b65a2e5af6d4352d6d0476` | Yes |
| `qwen4-35b-a3b-dflash2.q4_0-selq4.pack` | `222,655,488` | `af02d7e35c0f6f48124096cd695a823e15ae10e3c3770e63493dc8475ab946c3` | Yes |

### Critical Strata 0.1.79 Flags for DFlash2

- `--draft-tap block-input` is mandatory on `0.1.79` (the default is `output`, which taps the wrong tensor for RadixArk Qwen4 packs).
- `STRATA_DF2_HEAD=native` is mandatory for Russian workloads on 8 GiB VRAM: it reuses the target model's full `248,320`-token head instead of allocating a pruned `106,299`-token head from `draft_vocab.bin`.
- Without `--mtp` and without `STRATA_DF2_HEAD=native`, `--mtp-draft-vocab` must be passed explicitly or the engine exits with code `2`.

## Key Findings

### DFlash2 vs MTP (Phase 1, `dense-mixed-v1`, `--ram-keep-gib 4`, no vision)

| Arm | VRAM slots | Free VRAM | Prefill ~8K | Accept % | `ru` / `py` / `math` / `copy` / `long` accept | Median | Mean |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `mtp_mixed_s4` | 1379 | 798 MiB | 1244.2 | **80.1%** | **69 / 83 / 86 / 85 / 70** | **59.5** | **61.0** |
| `mtp_mixed_s5_cost` | 1396 | 818 MiB | 1242.8 | 78.3% | 62 / 86 / 86 / 94 / 58 | 58.6 | 58.5 |
| `df2_selq4_mixed_dv_s6` | 1409 | 901 MiB | 1223.1 | 58.9% | 18 / 74 / 81 / 79 / 29 | 55.0 | 52.0 |
| `df2_selq4_mixed_nat_s6` | **1515** | 940 MiB | **1246.1** | 66.4% | 38 / 77 / 83 / 89 / 37 | 55.8 | 54.4 |
| `df2_bf16_mixed_dv_s6` | 1302 | 909 MiB | 1224.8 | 60.8% | 25 / 66 / 85 / 84 / 34 | 53.8 | 52.1 |
| `df2_bf16_mixed_nat_s6` | 1408 | **973 MiB** | 1231.2 | 67.8% | 41 / 79 / 82 / 87 / 38 | 57.0 | 54.3 |

Switching DFlash2 from pruned `draft_vocab.bin` to `STRATA_DF2_HEAD=native` added `+106` VRAM slots (`1409 -> 1515`), `+7.5 pp` draft acceptance (`58.9% -> 66.4%`), and `+24.5%` Russian prose decode speed (`33.4 -> 41.6 tok/s`). Still, the native `Q5_K` MTP drafter outperforms RadixArk DFlash2 on Russian (`69-70%` vs `38-41%` acceptance).

DFlash2 hyperparameter sweeps (Phase 2) confirmed `--spec 6 --draft-conf 0.35` is the best balance:
- `--spec 8 --draft-conf 0.25`: collapses on Russian (`24.2 tok/s`, `41.9` median).
- `--spec 6 --draft-conf 0.55`: increases acceptance to `76.8%`, but shortens windows (`51.8` median).

### Vision: GPU vs CPU on 8 GiB VRAM

- GPU vision (`"gpu": true`) triggers `--vram-elastic` in resident RAM mode and forces a `2048 MiB` VRAM reserve (ignoring `--vram-reserve-mib 640`). That cuts expert cache from `1381` to `667` slots, triggers `11,913` SSD blob reads, drops prefill to `439 tok/s`, and caps decode at `38-43 tok/s`.
- CPU vision (`"gpu": false`, `"max_tokens": 512`) uses `0 MiB` VRAM, preserves all `1,450-1,727` expert cache slots, and completes Russian screenshot OCR + UI/color description in `11.7-13.6 s` total.

### Full CUDA-Pinned ExpertArena Unlock (`--ram-keep-gib 2`)

With 32 GiB RAM on Windows 11, available RAM before engine launch sits around `20.5-21.3 GiB`, while `ExpertArena` requires `18.25 GiB`.
- At `--ram-keep-gib 4` (and borderline `3`), Strata falls back to `FileExpertSource` resident RAM mode (`~62-63 tok/s` mean).
- At `--ram-keep-gib 2` (`STRATA_RESIDENT_HEADROOM_GIB=2`, `STRATA_ARENA_RAM_WAIT_S=0`), Strata reliably activates full `ExpertArena` (`12 GiB` CUDA-pinned + `4.1 GiB` VirtualLock + PCIe GPU compute share + `#4870` fast adaptive tier), lifting mean decode by `+14%` (`63.0 -> 71.9 tok/s`) with `0` SSD reads.

### Final Ranking (All with CPU Vision `max_tokens: 512`, `ctx 131K`, `kv int8 --kv-resident 16384`, `prefill 4096`)

| Configuration | Mode | Slots | Free VRAM | Hit rate | Prefill ~9K | Accept % | `ru` | `py` | `math` | `copy` | `long` | Median | Mean | Vision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `extended251` + `MTP s4` (Phase 4) | Arena | 1564 | 672 MiB | 74.2% | 1275.1 | 79.8% | **60.8** | **73.9** | **91.1** | **68.1** | **65.5** | **68.1** | **71.9** | **11.68 s** |
| `extended251` + `MTP s4` (Phase 5 verify) | Arena | 1555 | 720 MiB | 74.5% | 1273.9 | 79.6% | 58.3 | 71.6 | 84.6 | 65.4 | 62.7 | 65.4 | 68.5 | 13.07 s |
| `dense-mixed-v1` + `MTP s4` | Arena | 1450 | 701 MiB | 71.6% | 1271.5 | **80.8%** | 58.3 | 69.3 | 80.3 | 60.9 | 59.6 | 60.9 | 65.7 | 12.74 s |
| `extended251` + `DFlash2 selq4 native` | Arena | **1727** | **745 MiB** | **77.3%** | **1278.4** | 69.8% | 49.2 | 70.5 | 83.0 | 62.6 | 50.1 | 62.6 | 63.1 | 13.61 s |
| `dense-hq-q8` + `MTP s4` | Fallback | 1171 | 788 MiB | 65.2% | 1225.0 | 81.1% | 51.2 | 61.5 | 72.3 | 56.0 | 50.9 | 56.0 | 58.4 | 13.58 s |
| `GSQ-RCO IQ3_XXS-abliterated` (discarded) | Arena | 1975 | 800 MiB | 86.8% | 1023.0 | 69.0% | 40.5 | 58.9 | 73.2 | 57.0 | 41.8 | 57.0 | 54.3 | 16.26 s |

### Discarded Candidates

- **SC117 `GSQ-RCO IQ3_XXS-abliterated` (`14.02 GiB` trunk40):** Despite fitting comfortably with 1,975-2,227 VRAM slots, mixed `IQ1/IQ2/IQ3` lookup kernels ran slower on Turing SM75 (`53.0-54.3 tok/s` mean, `980-1023 tok/s` prefill), MTP acceptance fell (`69.0%` vs `79.6%`), and Russian OCR had a minor typo. Temporary files were deleted.
- **`dense-hq-q8.gguf`:** Costs ~390 VRAM slots vs `extended251` on 8 GiB VRAM, reducing throughput without clear quality upside in this suite (and leaked an English word into one Russian sentence).
- **Raw `dflash2-src` download:** Deleted after SHA-256-verified packing.

## Profiling & Bottleneck Removal (`STRATA_DECODE_TIMING=1`, `STRATA_MTP_PROFILE=1`)

Profiling our winning `extended251` + `MTP s4` + CPU Vision (`512`) run revealed two software-fixable bottlenecks:

1. **MTP `head gemv` dominated drafting (`73.8%`):** `1.235-1.294 ms` out of `1.679-1.714 ms` per MTP step went into the full `248,320`-token `Q8_0` draft head. Pruning with `--mtp-draft-vocab draft_vocab_cyrillic.bin` (`58,963` tokens, keeping Cyrillic) and quantizing it via `--mtp-q4 head` (`64.8 MiB` read per step vs `94.5 MiB`) cut `head gemv` by **`6.7x`** (`1.294 -> 0.193-0.214 ms`) and total MTP draft per step by **`2.7x`** (`1.714 -> 0.613-0.629 ms`).
2. **Adaptive tier wait/join:** Took `6.56 ms/window` (`16.9%`) in fallback mode and `1.62 ms/window` (`4.9%`) in `ExpertArena`. Adding `--adapt-async 1` reduced it to **`0.07-0.09 ms/window`** (`join: 0.00 ms`).

Using `--ram-keep-gib 1.5` ensured reliable `Full ExpertArena` activation on 32 GiB RAM.

### Bottleneck Sweep (All `FULL_ARENA=True`, `extended251`, CPU Vision `512`)

| Arm | `ru` | `py` | `math` | `copy` | `long` | Median | Mean | Accept % | Vision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bn_base_arena_clean` | 58.0 | 73.9 | 90.4 | 67.6 | 67.3 | 67.6 | 71.4 | 79.8% | 11.85 s |
| `bn_adapt_every4_s96` | 59.4 | 74.9 | 87.1 | 63.8 | 61.1 | 63.8 | 69.3 | 79.9% | 11.86 s |
| `bn_mtp_q4all_dv_cyr` | 58.5 | 72.8 | 88.4 | 68.6 | 62.4 | 68.6 | 70.1 | 77.4% | 11.85 s |
| `bn_adapt_async1` | 60.2 | 74.1 | 87.7 | **71.0** | 68.6 | 71.0 | 72.3 | **80.6%** | 11.99 s |
| `bn_mtp_dv_cyr` | 58.5 | 74.9 | 92.8 | 67.7 | 71.0 | 71.0 | 73.0 | 76.4% | **11.56 s** |
| `bn_mtp_q4head_dv_cyr` | 59.3 | 75.4 | **94.9** | 67.8 | 70.6 | 70.6 | 73.6 | 77.5% | 11.75 s |
| `bn_combo_q4head_adapt_async` | **65.6** | **77.5** | 92.8 | 67.1 | 71.6 | 71.6 | 74.9 | 80.2% | 11.74 s |
| `profile_combo_champion` | **65.6** | 74.4 | 94.4 | 69.6 | **72.9** | **72.9** | **75.4** | 77.5% | 11.65 s |

### Remaining Hardware-Bound Breakdown (`profile_combo_champion`)

- **Decode (`ru_prose`, `32.24 ms/window`):** `CPU experts` `14.50 ms` (45%), `GPU-reach wait` `13.34 ms` (41%), `MTP draft` `2.10 ms` (6.5%), `adapt wait+join` `0.08 ms` (0.2%), `commit/emit` `0.15 ms` (0.5%).
- **Decode (`copy_edit`, `54.71 ms/window`):** `CPU experts` `34.15 ms` (62%), `GPU-reach wait` `15.02 ms` (27%), `MTP draft` `2.55 ms` (4.7%), `adapt wait+join` `0.09 ms` (0.2%).
- **Short prefill (`76 tok`, `755 ms`, `Full ExpertArena`):** `gather` dropped `23x` vs fallback (`496 -> 21 ms`); remaining `518 ms` (69%) is PCIe Gen3 x16 `wait copy`.
- **Long prefill (`9,480 tok`, `7,288 ms`):** `gemm gate/up` 48.3%, `qsa attn` 11.2%, `hc read/write` 10.4%, `gdn` 7.2%, `wait copy` 2.6%, `PLE` 0.7%, `KV` 0.1%.

## Hardware Threading, `sm_75` Fusions & Custom AVX-2 / CUDA Patches

### CPU Worker Count & Spin Wait (`hw_pool_probe.json`, all with Q4 head + Cyrillic vocab + `--adapt-async 1`)

| Arm | Workers | `STRATA_POOL_SPIN_US` | Median | Mean | Prefill ~9K | Vision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hw_w5_base` | 5 | default | 71.4 | 72.9 | **1282.5** | 12.68 s |
| `hw_w6` | 6 | default | 67.3 | 71.1 | 1271.9 | 12.47 s |
| `hw_w8_ht` (SMT) | 8 | default | 46.6 | 49.2 | 1268.1 | 12.29 s |
| `hw_w10_ht` (SMT) | 10 | default | 44.7 | 47.7 | 1263.3 | **11.68 s** |
| `hw_w11_ht` (SMT) | 11 | default | 34.3 | 35.8 | 1245.2 | 12.45 s |
| `hw_w5_spin200` | 5 | `200` | 69.6 | **73.9** | 1270.6 | 11.86 s |

Hyper-Threading severely regresses AVX-2 MoE pool throughput (`49.2 -> 35.8 tok/s`) due to L1/L2 cache thrashing and barrier latency. Keep `--pool-workers 5` (+1 host thread = 6 physical cores) with `STRATA_POOL_SPIN_US=200`.

### Turing `sm_75` Runtime Fusion Screening (`sm75_fusions.json`, same thermal batch)

| Arm | Env flag | `ru` | `py` | `math` | `copy` | `long` | Median | Mean | Delta vs base |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f_base_spin200` | baseline | 49.3 | 67.9 | 88.2 | 59.8 | 63.1 | 63.1 | 65.7 | - |
| `f_exp_mode8` | `STRATA_EXP_MODE=8` | 61.0 | **71.2** | **88.5** | 60.0 | 64.6 | 64.6 | **69.1** | **+3.4** |
| `f_qfuse1` | `STRATA_QFUSE=1` | 62.7 | 68.0 | 87.3 | 61.2 | 63.0 | 63.0 | 68.4 | +2.7 |
| `f_gdn_split4` | `STRATA_GDN_SPLIT=4` | **63.6** | 66.8 | 86.6 | 61.6 | 63.5 | 63.6 | 68.4 | +2.7 |
| `f_side_mixer2` | `STRATA_SIDE_MIXER=2` | 62.9 | 69.6 | 86.6 | 61.5 | 61.3 | 62.9 | 68.4 | +2.7 |
| `f_gu_nt512` | `STRATA_GU_NT512=1` | 59.8 | 67.6 | 87.1 | **63.0** | 63.4 | 63.4 | 68.2 | +2.5 |
| `f_lfuse1` | `STRATA_LFUSE=1` | 61.6 | 67.2 | 84.9 | 60.2 | **65.7** | **65.7** | 67.9 | +2.2 |
| `f_i8tc_t5` | `STRATA_DENSE_I8_TC_MIN_T=5` | 61.0 | 66.6 | 83.4 | 59.9 | 62.3 | 62.3 | 66.6 | +0.9 |
| `f_i8tc_t4` | `STRATA_DENSE_I8_TC_MIN_T=4` | 59.8 | 64.9 | 81.3 | 60.2 | 60.5 | 60.5 | 65.3 | -0.4 |

### Custom Bit-Exact Patch ([sm75_avx2_qwen4_v1.patch](../patches/sm75_avx2_qwen4_v1.patch))

Applied to Strata `0.2.40` (commit `715c2c3`), compiled with `CUDA 13.0`, `MSVC 14.43`, `CMAKE_CUDA_ARCHITECTURES=75-real`, `Release`:

1. `engine/src/kernels/cpu/native_expert.cpp`: add missing `f.d_type == 12` (`Q4_K` down) to `kq256_rows` dispatch (unlocks `STRATA_KQ256=1` and `STRATA_KQ256_ZEN3=1`).
2. `engine/src/kernels/cpu/iq_avx2_rows.inl`: custom AVX-2 path for `IQ4_XS` (`TY == 23 && !STRATA_ROWS_VNNI`) loading 32 bytes (2 sub-blocks) once via `_mm256_broadcastsi128_si256` + `_mm256_permute2x128_si256` (halving loads, masks, shifts, and shuffles) and expanding accumulators `A = 2` for `NT = 3..4` (0-ULP bit-exact).
3. `engine/src/kernels/cuda/native_mmvq.cu`: add `kIlRows58_75` to `kIl58Arch` to remove the Turing `T = 5..6` dense MMVQ cliff, and widen `native_quantize_q8_1_il` host guard from `ncols <= 4` to `ncols <= 8`.
4. `engine/src/core/verify.cpp`: widen fused `native_quantize_q8_1_il` dispatch from `n <= 4` to `n <= 8`.

### Window Warm-up Latency Proof (`ms` per verify width `T`)

| Build | `T=1` | `T=2` | `T=3` | `T=4` | `T=5` | `T=6` | `T=8` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock `0.1.79` base (`hw_w5_verify_prof`) | 29 | 39 | 50 | 52 | **84** | 73 | - |
| Stock `0.1.79` + 6 fusions (`r3_stock_all`) | 26 | 36 | 44 | 49 | 63 | 67 | 84 |
| Custom `0.2.40` + patch (`r2_custom_all`) | 27 | 34 | 42 | 45 | **51** | **56** | **69** |

### Final SM75 v2 Paired A/B & Windows Power Plan Benchmark (`phase6b`, all `FULL_ARENA=True`, `extended251`, CPU Vision `512`, `--kv-resident 8192`)

SM75 v2 adds unlocked Turing INT8 Tensor Core Hyper-Connections (`4x mma.sync.aligned.m8n8k16`, `STRATA_HC_Q8_TC=1`) + in-place 128-bit coalesced SoA down/up with `__ldcs` (`STRATA_HC_SOA128=1`, `gr_parity` 0 failures; HC stage `5.10 -> 2.66 ms`, ~1.9x faster, ~270 GB/s GDDR6), optimized `fetch_blobs_kernel` (removed per-word 64-bit div, added `__ldcs`/`__stcs`), cleaned `iq_avx2_rows.inl` `TY==23`, and `STRATA_ADAPT_FETCH=2` replacing `--adapt-async 1`.

| Arm | Power Plan | Slots | Free VRAM | Hit % | Prefill ~9.5K | Accept % | `ru` | `py` | `math` | `copy` | `long` | Median | Mean | Vision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ab_v1_r1` (v1) | Balanced | 1712 | 452 MiB | 75.7% | 1266.0 | 76.1% | 67.0 | 74.6 | 95.3 | 70.2 | 61.9 | 70.2 | 73.8 | 14.91 s |
| `ab_v2_r1` (v2) | Balanced | 1766 | 426 MiB | **81.1%** | 1257.9 | 79.3% | 77.4 | 84.6 | 105.1 | 78.5 | 70.6 | 78.5 | 83.2 | 13.23 s |
| `ab_v2_r2` (v2) | Balanced | 1711 | 473 MiB | 79.8% | 1243.0 | **80.0%** | 75.9 | 83.4 | 103.1 | 80.3 | 75.7 | 80.3 | 83.7 | 13.60 s |
| `hp_v1_r1` (v1) | High Perf | 1740 | 440 MiB | 75.8% | 1375.3 | 79.5% | 82.1 | 87.3 | 110.6 | 83.9 | 77.6 | 83.9 | 88.3 | 10.37 s |
| **`hp_v2_r1` (v2)** | **High Perf** | **1790** | 430 MiB | 78.8% | **1379.7** | 78.5% | **87.8** | 98.3 | **123.5** | **95.4** | 82.6 | **95.4** | 97.5 | 10.77 s |
| **`hp_v2_r2` (v2)** | **High Perf** | **1790** | 430 MiB | 80.0% | 1361.9 | 79.1% | **87.8** | **99.9** | 122.6 | 93.2 | **84.8** | 93.2 | **97.7** | **10.03 s** |

- Under **High Performance**, v2 beats v1 by **+10.6% mean** (`88.3 -> 97.5-97.7 tok/s`) and **+11.1-13.7% median** (`83.9 -> 93.2-95.4 tok/s`).
- Under **Balanced**, warm paired A/B v2 beats v1 by **+13% mean** (`73.8 -> 83.2-83.7 tok/s`), **+12-14% median** (`70.2 -> 78.5-80.3 tok/s`), hit rate `75.7% -> 79.8-81.1%`, GPU-reach wait `-27%..-41%`.
- Switching Windows Power Plan from **Balanced** to **High Performance** lifts v2 by **+17% mean** (`83.2-83.7 -> 97.5-97.7 tok/s`) and cuts CPU Vision latency from `13.23-13.60 s` to `10.03-10.77 s`.
- Rejected candidates on SM75: `STRATA_HC_Q8_TC=2`, `STRATA_DENSE_I8_TC_MIN_T=3`, `STRATA_Q8_INPLACE=1`, `STRATA_IQ_MT_MIN=1`, `STRATA_GU_SWIGLU=1` / `B6_MMVQ_ROWS=1`.

### Observed Peak Values (SM75 v2, Windows High Performance)

| Metric | Peak value | Arm |
| --- | ---: | --- |
| Decode mean (5-task avg) | **97.7 tok/s** | `hp_v2_r2` |
| Decode median (5-task med) | **95.4 tok/s** | `hp_v2_r1` |
| `math_reason` decode | **123.5 tok/s** | `hp_v2_r1` |
| `py_code` decode | **99.9 tok/s** | `hp_v2_r2` |
| `copy_edit` decode | **95.4 tok/s** | `hp_v2_r1` |
| `ru_prose` decode | **87.8 tok/s** | `hp_v2_r1` / `hp_v2_r2` |
| `long_ru` (~9.5K ctx) decode | **84.8 tok/s** | `hp_v2_r2` |
| Long prefill (~9.5K prompt) | **1379.7 tok/s** | `hp_v2_r1` |
| CPU Vision OCR + answer (`max_tokens: 512`) | **10.03 s** | `hp_v2_r2` |

## Recommended Settings (Final Portable Build)

Installed binary: `dist/Strata Studio/engine/strata.exe` (`0.2.40-sm75-v2` / CLI `0.1.92`, `75-real`, `59.0 MiB`).
Ready profile: `dist/Strata Studio/profiles/Optimum-251-SM75-Custom.json`.

```text
Windows Power Plan: High Performance (mandatory on Windows for full CPU MoE speed)
Dense overlay:      extended251.gguf (also used for --embd-gguf)
Drafter (primary):  MTP Q5_K, --spec 4 --spec-min-p 0.5 --mtp-q4 head --mtp-draft-vocab draft_vocab_cyrillic.bin --pool-workers 5
Drafter (alt):      DFlash2 selq4, --draft-tap block-input --draft-fallback none --draft-conf 0.35 --spec 6, STRATA_DF2_HEAD=native
Vision:             mmproj-BF16.gguf, CPU (gpu: false), max_tokens: 512
Context / KV:       --max-context 131072 --kv int8 --kv-resident 8192 --prefill 4096
Memory:             --ram-keep-gib 1.0 --vram-reserve-mib 256 --ple-io direct --prompt-cache 5 --conversation-cache-mib 0
Env:                STRATA_SM75_PERF=1, STRATA_SELECT_SIMT=1, STRATA_BF16_TC=1, STRATA_RESIDENT_HEADROOM_GIB=2, STRATA_ARENA_RAM_WAIT_S=0, STRATA_POOL_SPIN_US=200, STRATA_EXP_MODE=8, STRATA_QFUSE=1, STRATA_LFUSE=1, STRATA_GDN_SPLIT=4, STRATA_SIDE_MIXER=2, STRATA_GU_NT512=1, STRATA_HC_Q8_TC=1, STRATA_HC_SOA128=1, STRATA_HC_WIDE=0, STRATA_ADAPT_FETCH=2, STRATA_PCIE_FETCH_OVERLAP=1, STRATA_SH_Q8_REUSE=1, STRATA_SH_STREAM=1, STRATA_L2_PF=1, STRATA_SMALL_UNR=3, STRATA_Q80_ROWS1=1, STRATA_PLE_COMPACT=1, STRATA_PLE_COPY_STREAM=1, STRATA_HC_UPMIX=1, STRATA_PF_FUSED_KQ=1, STRATA_WDDM_SHARED_RESERVE_MIB=256
```

Notes:
- `--mtp-q4 head` and `--mtp-draft-vocab` are lossless for output quality: every drafted token is still strictly verified by the target model.
- `STRATA_ADAPT_FETCH=2` replaces `--adapt-async 1` in v2 and boosts expert cache hit rate to `78.8-80.0%`.
- `STRATA_KQ256=0` (unset) is preferred on Comet Lake `i7-10750H`; users on Zen 3+ can test `STRATA_KQ256=1 STRATA_KQ256_ZEN3=1`.
- `--ram-keep-gib 1.0`, `--vram-reserve-mib 256`, and `STRATA_WDDM_SHARED_RESERVE_MIB=256` match the live `ExpertArena` profile; `--vram-reserve-mib 512` is a conservative alternative if more desktop VRAM headroom is needed.
- Remove `--native-head-gguf` when using `dense-mixed-v1` or `extended251` (only needed for `dense-hq-q8`'s `Q8_0` head).
- Remove `STRATA_ADAPT_OVERLAP_RESIDENT=1` (inactive without `STRATA_ADAPT_OVERLAP=1`, which regresses on Windows laptops).
