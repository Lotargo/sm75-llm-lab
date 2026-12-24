# Qwen4-35B-A3B DFlash2 vs MTP & 8 GiB SM75 Optimization Report

Date: 2026-12-25

## Hardware & Engine

- GPU: RTX 2070 Super Mobile 8 GiB (Turing SM75, PCIe Gen3 x16, 115 W TDP)
- CPU: Intel Core i7-10750H (6C/12T, AVX-2)
- RAM: 32 GiB
- OS: Windows 11
- Engine: Strata `0.1.79` (commit `bda530469671`, CUDA `13.0`, archs `75/86/89/120`)
- Target model: `Qwen4-35B-A3B-UD-IQ4_XS` (`trunk40.gguf`, 18.55 GiB + Unsloth PLE shard 10.73 GiB)
- Vision projector: `mmproj-BF16.gguf` (861 MiB, BF16 required by `strata-vision`)
- Data file: [summary.json](results/summary.json)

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

## Recommended Settings

```text
Dense overlay:     extended251.gguf (also used for --embd-gguf)
Drafter (primary): MTP Q5_K, --spec 4 --spec-min-p 0.5
Drafter (alt):     DFlash2 selq4, --draft-tap block-input --draft-fallback none --draft-conf 0.35 --spec 6, STRATA_DF2_HEAD=native
Vision:            mmproj-BF16.gguf, CPU (gpu: false), max_tokens: 512
Context / KV:      --max-context 131072 --kv int8 --kv-resident 16384 --prefill 4096
Memory:            --ram-keep-gib 2 --vram-reserve-mib 512 --ple-io direct --prompt-cache 5 --conversation-cache-mib 0
Env:               STRATA_SM75_PERF=1, STRATA_SELECT_SIMT=1, STRATA_BF16_TC=1, STRATA_RESIDENT_HEADROOM_GIB=2, STRATA_ARENA_RAM_WAIT_S=0
```

Notes:
- Remove `--native-head-gguf` when using `dense-mixed-v1` or `extended251` (only needed for `dense-hq-q8`'s `Q8_0` head).
- Remove `STRATA_ADAPT_OVERLAP_RESIDENT=1` (inactive without `STRATA_ADAPT_OVERLAP=1`, which regresses on Windows laptops).
