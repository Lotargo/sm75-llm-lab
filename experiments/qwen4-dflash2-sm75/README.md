# Qwen4-35B-A3B on 8 GiB Turing (SM75)

**English** · [Русский](README.ru.md) · [Full benchmark archive](results/report.md) · [Raw data (`summary.json`)](results/summary.json) · [Patch](patches/sm75_avx2_qwen4_v1.patch)

Custom-patched **Strata** build and portable desktop wrapper (**Strata Studio**) tuned for running `Qwen4-35B-A3B-UD-IQ4_XS` (`trunk40.gguf`, 18.55 GiB + 10.73 GiB PLE shard, 131K context, CPU vision `mmproj-BF16.gguf`) on an **8 GiB RTX 2070 Super Mobile (Turing SM75)** with **Intel Core i7-10750H (6C/12T, AVX-2)** and **32 GiB RAM**.

> [!IMPORTANT]
> **Compatibility & Boundary (Patched Engine vs Stock Strata):**
> - This setup uses a **custom-patched Strata engine** (`0.2.40-sm75-custom`, base commit `715c2c3`, CUDA `13.0`, `75-real`, `66.9 MB`) with [sm75_avx2_qwen4_v1.patch](patches/sm75_avx2_qwen4_v1.patch). It is **not** stock upstream Strata `0.1.79`.
> - **Strata Studio** is a desktop GUI wrapper packaged around this **patched** engine and Strata's bundled terminal server (`serve`, web chat, OpenAI/Anthropic API). Do **not** assume that pointing the UI at an unmodified upstream Strata binary will accept all flags or reproduce these speeds.
> - All numbers were measured on **one laptop** under Windows 11 Home (`~8 GiB` RAM and `~0.7 GiB` VRAM occupied by the OS, `~7.6 GiB` usable VRAM ceiling). Different GPUs, CPUs (Zen 3+, AVX-512, Ampere/Ada/Blackwell), or headless Linux servers will have different headroom and require re-tuning.
> - **Minimum free RAM before launch:** keep at least **~20 GiB of free RAM** available before starting the server (close heavy browsers/apps). If free RAM drops below the `ExpertArena` requirement (`18.25 GiB`), Strata falls back to SSD streaming and decode speed collapses.

## What's Changed From Stock Strata

1. **Patched engine ([sm75_avx2_qwen4_v1.patch](patches/sm75_avx2_qwen4_v1.patch)):**
   - Custom AVX-2 `IQ4_XS` kernel with 32-byte (2 sub-block) loads and widened accumulators (0-ULP bit-exact).
   - Added `kIlRows58_75` MMVQ table for Turing SM75 to eliminate the `T = 5..6` verify latency cliff (`84 -> 51 ms` at `T=5`).
   - Widened fused `native_quantize_q8_1_il` dispatch from `<= 4` to `<= 8`.
   - Fixed missing `Q4_K` down (`f.d_type == 12`) dispatch in `kq256_rows`.
2. **Portable GUI wrapper (`Strata Studio`):**
   - Visual configuration for ComfyUI-style model folders (`checkpoints/`, `packs/`, `tokenizers/`, `dense_overlays/`, `embeddings/`, `ple/`, `mtp/`, `dflash2/`, `profiles/`, `vision/`).
   - Built-in web chat launcher, live OpenCode/OpenAI/Anthropic/SDK snippets, bilingual UI (English default, Russian in Settings), and `minimal` low-VRAM theme by default.
   - Keeps models completely outside the application bundle.

## Portable GUI Wrapper

The desktop wrapper used with this patched engine lives in [`strata-studio/`](../../strata-studio/README.md) (screenshots, defaults, build instructions, and portable `models/` layout).

## Final Best Results (CPU Vision `max_tokens: 512`, `ctx 131K`, `kv int8 --kv-resident 16384`)

Deterministic (`temperature: 0`) 5-task suite (`ru_prose`, `py_code`, `math_reason`, `copy_edit`, `long_ru` ~9.5K ctx) plus Russian screenshot OCR (`vision_cpu`), all running in full CUDA-pinned `ExpertArena` mode with `extended251.gguf` and `MTP Q5_K s4`.

| Build / Configuration | Prefill ~9.5K | Accept % | `ru` | `py` | `math` | `copy` | `long` | Median | Mean | Vision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock `0.1.79` + MTP `s4` (Phase 4, pre-tuning) | 1275.1 | 79.8% | 60.8 | 73.9 | 91.1 | 68.1 | 65.5 | 68.1 | 71.9 | 11.68 s |
| Stock `0.1.79` + 6 SM75 fusions (`r3_stock_all`) | 1335.5 | **80.8%** | 76.8 | 87.8 | 110.5 | 81.1 | 78.3 | 81.1 | 86.9 | 9.83 s |
| **Patched `0.2.40` (`r2_custom_nokq`)** | **1365.6** | 78.7% | 80.9 | 89.5 | 110.0 | **85.0** | **80.1** | **85.0** | **89.1** | **9.61 s** |
| **Patched `0.2.40` (`r3_custom_all`)** | 1364.2 | 79.9% | **82.9** | **90.0** | **111.6** | 84.6 | 75.0 | 84.6 | 88.8 | 9.85 s |

`custom_all` outperformed `stock_all` in **3 out of 3** interleaved paired A/B rounds on mean decode, median decode, and prefill. Observed single-metric peaks across all runs: **111.6 tok/s** (`math_reason`), **90.1 tok/s** (`py_code`), **1466.7 tok/s** long prefill, and **9.61 s** CPU vision OCR + answer.

For the full experimental history (DFlash2 vs MTP, GPU vs CPU vision, discarded candidates, profiling breakdowns, CPU worker/HT sweeps, SM75 fusion screening, warm-up latency proof, and DFlash2 pack SHA-256), see [results/report.md](results/report.md).

## Recommended Profile

Saved as `Optimum-251-SM75-Custom.json` in the portable bundle (`profiles/`):

```text
Dense overlay:     extended251.gguf (also used for --embd-gguf)
Drafter (primary): MTP Q5_K, --spec 4 --spec-min-p 0.5 --mtp-q4 head --mtp-draft-vocab draft_vocab_cyrillic.bin --adapt-async 1 --pool-workers 5
Drafter (alt):     DFlash2 selq4, --draft-tap block-input --draft-fallback none --draft-conf 0.35 --spec 6, STRATA_DF2_HEAD=native
Vision:            mmproj-BF16.gguf, CPU (gpu: false), max_tokens: 512
Context / KV:      --max-context 131072 --kv int8 --kv-resident 16384 --prefill 4096
Memory:            --ram-keep-gib 0.5 --vram-reserve-mib 256 --ple-io direct --prompt-cache 5 --conversation-cache-mib 0
Env:               STRATA_SM75_PERF=1, STRATA_SELECT_SIMT=1, STRATA_BF16_TC=1, STRATA_RESIDENT_HEADROOM_GIB=2, STRATA_ARENA_RAM_WAIT_S=0, STRATA_POOL_SPIN_US=200, STRATA_EXP_MODE=8, STRATA_QFUSE=1, STRATA_LFUSE=1, STRATA_GDN_SPLIT=4, STRATA_SIDE_MIXER=2, STRATA_GU_NT512=1, STRATA_WDDM_SHARED_RESERVE_MIB=256
```

Notes:
- `--mtp-q4 head`, `--mtp-draft-vocab`, and `--adapt-async 1` are lossless for output quality because every drafted token is strictly verified by the target model.
- Keep `STRATA_KQ256=0` (unset) on Comet Lake `i7-10750H`; on Zen 3+ CPUs, test `STRATA_KQ256=1 STRATA_KQ256_ZEN3=1`.
- If you need more desktop RAM/VRAM headroom, use `--ram-keep-gib 1.0` and `--vram-reserve-mib 512`.
