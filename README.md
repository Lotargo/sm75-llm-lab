# SM75 LLM Lab

**English** · [Русский](README.ru.md) · [Apache-2.0](LICENSE) · [Notices](NOTICE.md)

Monorepo for **NVIDIA Turing (SM75, 8 GiB RTX 2070 Super Mobile)** LLM inference research, custom engine patches, portable desktop tooling, and reproducible conversion utilities.

No model weights are stored in or distributed by this repository.

## Repository Map

| Path | Purpose |
| --- | --- |
| [`strata-studio/`](strata-studio/README.md) | **Strata Studio** portable Windows GUI wrapper (bilingual `en`/`ru`, default `minimal` low-VRAM theme, portable `models/` layout, OpenCode/OpenAI/Anthropic/SDK snippets, screenshots) |
| [`dense_converter/`](dense_converter/README.md) | **Strata Forge** portable Windows GUI & CLI converter (`en`/`ru`, default `minimal` low-VRAM theme): universal LLM / MoE mixed-precision `.gguf` quantizer (HF folders & raw GGUF) + diffusion / encoder native ComfyUI ConvRot `.safetensors` |
| [`experiments/qwen4-dflash2-sm75/`](experiments/qwen4-dflash2-sm75/README.md) | **Qwen4-35B-A3B** SM75 optimization: final SM75 v2 results, patched engine diff ([`sm75_avx2_qwen4_v2.patch`](experiments/qwen4-dflash2-sm75/patches/sm75_avx2_qwen4_v2.patch)), archived full report ([`results/report.md`](experiments/qwen4-dflash2-sm75/results/report.md)), and raw [`summary.json`](experiments/qwen4-dflash2-sm75/results/summary.json) |
| [`experiments/qwen4-cr75/`](experiments/qwen4-cr75/README.md) | Earlier Qwen4 SM75 projection tests and patch archive |
| [`experiments/krea2-fast-sm75/`](experiments/krea2-fast-sm75/README.md) | Krea 2 / Moody v4 fast-stack benchmarks |
| [`cuda/`](cuda/) · [`scripts/`](scripts/) · [`results/`](results/) | Archived `Qwen3 4B` SM75 experiments (`INT8 ConvRot`, `W4A4 ConvRot`, `TQK6/7`, `llama.cpp Q8_0`) and benchmark reports |

## Compatibility & Engine Boundary

> [!IMPORTANT]
> - The **Qwen4-35B-A3B** numbers use a **custom-patched Strata engine** (`0.2.40-sm75-v2` / CLI `0.1.92`, base commit `715c2c3`, CUDA `13.0`, `75-real`) with [`sm75_avx2_qwen4_v2.patch`](experiments/qwen4-dflash2-sm75/patches/sm75_avx2_qwen4_v2.patch). It is **not** unmodified upstream Strata `0.1.79`.
> - **Strata Studio** bundles this SM75 v2 patched engine (`75-real`, Turing GPUs) together with Strata's terminal server (`serve`). Running the UI over an unmodified upstream binary will not necessarily accept all flags or match the measured speeds.
> - **Windows Power Plan:** on Windows, switch the power plan to **High Performance** before running CPU-assisted MoE inference. Under the default **Balanced** plan, CPU frequency throttling drops Qwen4-35B-A3B decode speed from `97.7` down to `83.2-83.7 tok/s` mean.
> - All timings were collected on one laptop (`RTX 2070 Super Mobile 8 GiB`, `Intel Core i7-10750H` 6C/12T AVX-2, `32 GiB` DDR4-2933, Windows 11 Home). Different hardware or headless Linux servers have different memory headroom and need re-tuning.
> - **Minimum free RAM before launch (`Qwen4-35B-A3B`):** ensure at least **~20 GiB of free RAM** before starting the engine (close heavy browsers/apps). Otherwise Strata drops out of CUDA-pinned `ExpertArena` (`0` SSD reads) into SSD streaming fallback and decode speed drops sharply.

## Headline Results (`Qwen4-35B-A3B`, `ctx 131K`, CPU Vision `max_tokens: 512`)

Measured on Windows 11 with **High Performance** power plan (plus **Balanced** comparison for reference):

| Build / Power Plan | Prefill ~9.5K | Accept % | Median | Mean | Math peak | Vision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Patched `0.2.40` v1 (Balanced, `ab_v1_r1`) | 1266.0 | 76.1% | 70.2 | 73.8 | 95.3 | 14.91 s |
| Patched `0.2.40` v2 (Balanced, `ab_v2_r2`) | 1243.0 | **80.0%** | 80.3 | 83.7 | 103.1 | 13.60 s |
| Patched `0.2.40` v1 (High Performance, `hp_v1_r1`) | 1375.3 | 79.5% | 83.9 | 88.3 | 110.6 | 10.37 s |
| **Patched `0.2.40` v2 (High Performance, `hp_v2_r1`)** | **1379.7** | 78.5% | **95.4** | 97.5 | **123.5** | 10.77 s |
| **Patched `0.2.40` v2 (High Performance, `hp_v2_r2`)** | 1361.9 | 79.1% | 93.2 | **97.7** | 122.6 | **10.03 s** |

See [`experiments/qwen4-dflash2-sm75/README.md`](experiments/qwen4-dflash2-sm75/README.md) for the full per-task table and recommended profile, and [`experiments/qwen4-dflash2-sm75/results/report.md`](experiments/qwen4-dflash2-sm75/results/report.md) for the complete benchmark archive.

## Companion Repositories

- [sm75-quant-lab](https://github.com/Lotargo/sm75-quant-lab) - public diffusion/encoder benchmarks and tools
- [sm75-quant-studio](https://github.com/Lotargo/sm75-quant-studio) - Windows GUI/CLI converter
- [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) - bit-exact RGB reference
- [Upstream Strata](https://github.com/Niko1221/Strata/tree/715c2c3b1d19d4b87b1a930e20a3286d25765d11)
