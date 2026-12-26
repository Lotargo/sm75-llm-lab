# Qwen4-35B-A3B on 8 GiB Turing (SM75)

**English** · [Русский](README.ru.md) · [Full benchmark archive](results/report.md) · [Raw data (`summary.json`)](results/summary.json) · [Patch v2](patches/sm75_avx2_qwen4_v2.patch)

Custom-patched **Strata** build (`SM75 v2`) and portable desktop wrapper (**Strata Studio**) tuned for running `Qwen4-35B-A3B-UD-IQ4_XS` (`trunk40.gguf`, 18.55 GiB + 10.73 GiB PLE shard, 131K context, CPU vision `mmproj-BF16.gguf`) on an **8 GiB RTX 2070 Super Mobile (Turing SM75)** with **Intel Core i7-10750H (6C/12T, AVX-2)** and **32 GiB RAM**.

> [!IMPORTANT]
> **Compatibility & Boundary (Patched Engine vs Stock Strata):**
> - This setup uses a **custom-patched Strata engine** (`0.2.40-sm75-v2` / CLI `0.1.92`, base commit `715c2c3`, CUDA `13.0`, `75-real`, `59.0 MiB`) with [sm75_avx2_qwen4_v2.patch](patches/sm75_avx2_qwen4_v2.patch). It is **not** stock upstream Strata `0.1.79`.
> - **Strata Studio** bundles this **patched SM75 v2** engine together with Strata's terminal server (`serve`, web chat, OpenAI/Anthropic API). Do **not** assume that pointing the UI at an unmodified upstream Strata binary will accept all flags or reproduce these speeds.
> - **Windows Power Plan (Mandatory for Peak Speed):** on Windows, switch the power plan to **High Performance** (`powercfg /setactive SCHEME_MIN` or Control Panel -> Power Options -> High Performance). Under the default **Balanced** plan, Windows throttles CPU boost clocks during MoE expert offload, dropping mean decode speed from **97.7 tok/s** down to **83.2-83.7 tok/s**.
> - All numbers were measured on **one laptop** under Windows 11 Home (`~8 GiB` RAM and `~0.7 GiB` VRAM occupied by the OS, `~7.6 GiB` usable VRAM ceiling). Different GPUs, CPUs (Zen 3+, AVX-512, Ampere/Ada/Blackwell), or headless Linux servers will have different headroom and require re-tuning.
> - **Minimum free RAM before launch:** keep at least **~20 GiB of free RAM** available before starting the server (close heavy browsers/apps). If free RAM drops below the `ExpertArena` requirement (`18.25 GiB`), Strata falls back to SSD streaming and decode speed collapses.

## What's Changed From Stock Strata

1. **Patched SM75 v2 engine ([sm75_avx2_qwen4_v2.patch](patches/sm75_avx2_qwen4_v2.patch)):**
   - **SM75 INT8 Tensor Core Hyper-Connections + 128-bit SoA (`fused_gr.cu`):** unlocked Turing `4x mma.sync.aligned.m8n8k16` INT8 Tensor Cores (`STRATA_HC_Q8_TC=1`) plus in-place 128-bit coalesced SoA down/up with `__ldcs` (`STRATA_HC_SOA128=1`, `gr_parity` 0 failures; HC stage `5.10 -> 2.66 ms`, ~1.9x faster, ~270 GB/s GDDR6).
   - **Optimized `fetch_blobs_kernel` (`verify_kernels.cu`):** removed per-word 64-bit integer division and added streaming `__ldcs`/`__stcs` loads/stores.
   - **Custom AVX-2 `IQ4_XS` kernel (`iq_avx2_rows.inl`):** 32-byte (2 sub-block) loads with widened accumulators (0-ULP bit-exact) and cleaned `TY==23` hot loop.
   - **Turing verify & dispatch fixes (`native_mmvq.cu`, `verify.cpp`, `native_expert.cpp`):** added `kIlRows58_75` MMVQ table for Turing SM75 (`84 -> 51 ms` at `T=5`), widened fused `native_quantize_q8_1_il` dispatch from `<= 4` to `<= 8`, and fixed missing `Q4_K` down (`f.d_type == 12`) dispatch in `kq256_rows`.
   - **Turing-tuned runtime profile:** switched from `--adapt-async 1` to `STRATA_ADAPT_FETCH=2` + `--kv-resident 8192` (`1790` VRAM expert slots, `78.8-80.0%` hit rate) + Turing-safe fusion flags (`STRATA_PCIE_FETCH_OVERLAP=1`, `STRATA_SH_Q8_REUSE=1`, `STRATA_SH_STREAM=1`, `STRATA_L2_PF=1`, `STRATA_SMALL_UNR=3`, `STRATA_Q80_ROWS1=1`, `STRATA_PLE_COMPACT=1`, `STRATA_PLE_COPY_STREAM=1`, `STRATA_HC_UPMIX=1`, `STRATA_PF_FUSED_KQ=1`).
2. **Portable GUI wrapper (`Strata Studio`):**
   - Visual configuration for ComfyUI-style model folders (`checkpoints/`, `packs/`, `tokenizers/`, `dense_overlays/`, `embeddings/`, `ple/`, `mtp/`, `dflash2/`, `profiles/`, `vision/`).
   - Built-in web chat launcher, live OpenCode/OpenAI/Anthropic/SDK snippets, bilingual UI (English default, Russian in Settings), and `minimal` low-VRAM theme by default.
   - Keeps models completely outside the application bundle.

## Portable GUI Wrapper

The desktop wrapper used with this patched engine lives in [`strata-studio/`](../../strata-studio/README.md) (screenshots, defaults, build instructions, and portable `models/` layout).

## Final SM75 v2 Results (CPU Vision `max_tokens: 512`, `ctx 131K`, `kv int8 --kv-resident 8192`)

Deterministic (`temperature: 0`) 5-task suite (`ru_prose`, `py_code`, `math_reason`, `copy_edit`, `long_ru` ~9.5K ctx) plus Russian screenshot OCR (`vision_cpu`), all running in full CUDA-pinned `ExpertArena` mode with `extended251.gguf` and `MTP Q5_K s4`.

| Build / Windows Power Plan | Slots | Hit % | Prefill ~9.5K | Accept % | `ru` | `py` | `math` | `copy` | `long` | Median | Mean | Vision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Patched `0.2.40` v1 (Balanced, `ab_v1_r1`) | 1712 | 75.7% | 1266.0 | 76.1% | 67.0 | 74.6 | 95.3 | 70.2 | 61.9 | 70.2 | 73.8 | 14.91 s |
| Patched `0.2.40` v2 (Balanced, `ab_v2_r1`) | 1766 | **81.1%** | 1257.9 | 79.3% | 77.4 | 84.6 | 105.1 | 78.5 | 70.6 | 78.5 | 83.2 | 13.23 s |
| Patched `0.2.40` v2 (Balanced, `ab_v2_r2`) | 1711 | 79.8% | 1243.0 | **80.0%** | 75.9 | 83.4 | 103.1 | 80.3 | 75.7 | 80.3 | 83.7 | 13.60 s |
| Patched `0.2.40` v1 (High Perf, `hp_v1_r1`) | 1740 | 75.8% | 1375.3 | 79.5% | 82.1 | 87.3 | 110.6 | 83.9 | 77.6 | 83.9 | 88.3 | 10.37 s |
| **Patched `0.2.40` v2 (High Perf, `hp_v2_r1`)** | **1790** | 78.8% | **1379.7** | 78.5% | **87.8** | 98.3 | **123.5** | **95.4** | 82.6 | **95.4** | 97.5 | 10.77 s |
| **Patched `0.2.40` v2 (High Perf, `hp_v2_r2`)** | **1790** | 80.0% | 1361.9 | 79.1% | **87.8** | **99.9** | 122.6 | 93.2 | **84.8** | 93.2 | **97.7** | **10.03 s** |

Key gains from SM75 v2 + Windows **High Performance** power plan:
- **+10.6% mean / +11-13.7% median over v1** on High Performance (`88.3 -> 97.5-97.7 tok/s` mean, `83.9 -> 93.2-95.4 tok/s` median), and **+13% mean** on Balanced (`73.8 -> 83.2-83.7 tok/s`).
- **+17% gain from switching Windows Power Plan from Balanced to High Performance** (`83.2-83.7 -> 97.5-97.7 tok/s` mean, CPU Vision `13.23-13.60 s -> 10.03-10.77 s`).
- Observed single-metric peaks: **123.5 tok/s** (`math_reason`), **99.9 tok/s** (`py_code`), **95.4 tok/s** (`copy_edit`), **87.8 tok/s** (`ru_prose`), **84.8 tok/s** (`long_ru` ~9.5K ctx), **1379.7 tok/s** long prefill, and **10.03 s** CPU vision OCR + answer.

For the full experimental history (DFlash2 vs MTP, GPU vs CPU vision, discarded candidates, profiling breakdowns, CPU worker/HT sweeps, SM75 fusion screening, and DFlash2 pack SHA-256), see [results/report.md](results/report.md).

## Recommended Profile

Saved as `Optimum-251-SM75-Custom.json` in the portable bundle (`profiles/`):

```text
Windows Power Plan: High Performance (recommended for peak CPU MoE offload speed)
Dense overlay:      extended251.gguf (also used for --embd-gguf)
Drafter (primary):  MTP Q5_K, --spec 4 --spec-min-p 0.5 --mtp-q4 head --mtp-draft-vocab draft_vocab_cyrillic.bin --pool-workers 5
Drafter (alt):      DFlash2 selq4, --draft-tap block-input --draft-fallback none --draft-conf 0.35 --spec 6, STRATA_DF2_HEAD=native
Vision:             mmproj-BF16.gguf, CPU (gpu: false), max_tokens: 512
Context / KV:       --max-context 131072 --kv int8 --kv-resident 8192 --prefill 4096
Memory:             --ram-keep-gib 1.0 --vram-reserve-mib 256 --ple-io direct --prompt-cache 5 --conversation-cache-mib 0
Env:                STRATA_SM75_PERF=1, STRATA_SELECT_SIMT=1, STRATA_BF16_TC=1, STRATA_RESIDENT_HEADROOM_GIB=2, STRATA_ARENA_RAM_WAIT_S=0, STRATA_POOL_SPIN_US=200, STRATA_EXP_MODE=8, STRATA_QFUSE=1, STRATA_LFUSE=1, STRATA_GDN_SPLIT=4, STRATA_SIDE_MIXER=2, STRATA_GU_NT512=1, STRATA_HC_Q8_TC=1, STRATA_HC_SOA128=1, STRATA_HC_WIDE=0, STRATA_ADAPT_FETCH=2, STRATA_PCIE_FETCH_OVERLAP=1, STRATA_SH_Q8_REUSE=1, STRATA_SH_STREAM=1, STRATA_L2_PF=1, STRATA_SMALL_UNR=3, STRATA_Q80_ROWS1=1, STRATA_PLE_COMPACT=1, STRATA_PLE_COPY_STREAM=1, STRATA_HC_UPMIX=1, STRATA_PF_FUSED_KQ=1, STRATA_WDDM_SHARED_RESERVE_MIB=256
```

Notes:
- `--mtp-q4 head` and `--mtp-draft-vocab` are lossless for output quality because every drafted token is strictly verified by the target model.
- `STRATA_ADAPT_FETCH=2` replaces `--adapt-async 1` in SM75 v2 and raises VRAM expert cache hit rate from `~75.7%` to `78.8-80.0%`.
- Keep `STRATA_KQ256=0` (unset) on Comet Lake `i7-10750H`; on Zen 3+ CPUs, test `STRATA_KQ256=1 STRATA_KQ256_ZEN3=1`.
- Rejected on SM75 (do not enable): `STRATA_HC_Q8_TC=2`, `STRATA_DENSE_I8_TC_MIN_T=3`, `STRATA_Q8_INPLACE=1`, `STRATA_IQ_MT_MIN=1`.
- If you need more desktop VRAM headroom, increase `--vram-reserve-mib 512`.
