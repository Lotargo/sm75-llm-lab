# SM75 LLM Lab

**English** · [Русский](README.ru.md) · [Apache-2.0](LICENSE) · [Notices](NOTICE.md)

Monorepo for **NVIDIA Turing (SM75, 8 GiB RTX 2070 Super Mobile)** LLM inference research, custom engine patches, portable desktop tooling, and reproducible conversion utilities.

No model weights are stored in or distributed by this repository.

## Repository Map

| Path | Purpose |
| --- | --- |
| [`strata-studio/`](strata-studio/README.md) | **Strata Studio** portable Windows GUI wrapper (bilingual `en`/`ru`, default `minimal` low-VRAM theme, portable `models/` layout, OpenCode/OpenAI/Anthropic/SDK snippets, screenshots) |
| [`dense_converter/`](dense_converter/README.md) | **Strata Forge** portable Windows GUI & CLI converter (`en`/`ru`, default `minimal` low-VRAM theme): universal LLM / MoE mixed-precision `.gguf` quantizer (HF folders & raw GGUF) + diffusion / encoder native ComfyUI ConvRot `.safetensors` |
| [`experiments/qwen4-dflash2-sm75/`](experiments/qwen4-dflash2-sm75/README.md) | **Qwen4-35B-A3B** SM75 optimization: final best results, patched engine diff ([`sm75_avx2_qwen4_v1.patch`](experiments/qwen4-dflash2-sm75/patches/sm75_avx2_qwen4_v1.patch)), archived full report ([`results/report.md`](experiments/qwen4-dflash2-sm75/results/report.md)), and raw [`summary.json`](experiments/qwen4-dflash2-sm75/results/summary.json) |
| [`experiments/qwen4-cr75/`](experiments/qwen4-cr75/README.md) | Earlier Qwen4 SM75 projection tests and patch archive |
| [`experiments/krea2-fast-sm75/`](experiments/krea2-fast-sm75/README.md) | Krea 2 / Moody v4 fast-stack benchmarks |
| [`cuda/`](cuda/) · [`scripts/`](scripts/) · [`results/`](results/) | Archived `Qwen3 4B` SM75 experiments (`INT8 ConvRot`, `W4A4 ConvRot`, `TQK6/7`, `llama.cpp Q8_0`) and benchmark reports |

## Compatibility & Engine Boundary

> [!IMPORTANT]
> - The **Qwen4-35B-A3B** numbers use a **custom-patched Strata engine** (`0.2.40-sm75-custom`, base commit `715c2c3`, CUDA `13.0`, `75-real`) with [`sm75_avx2_qwen4_v1.patch`](experiments/qwen4-dflash2-sm75/patches/sm75_avx2_qwen4_v1.patch). It is **not** unmodified upstream Strata `0.1.79`.
> - **Strata Studio** is built to wrap this patched engine and Strata's terminal server (`serve`). Running the UI over an unmodified upstream binary will not necessarily accept all flags or match the measured speeds.
> - All timings were collected on one laptop (`RTX 2070 Super Mobile 8 GiB`, `Intel Core i7-10750H` 6C/12T AVX-2, `32 GiB` DDR4-2933, Windows 11 Home). Different hardware or headless Linux servers have different memory headroom and need re-tuning.
> - **Minimum free RAM before launch (`Qwen4-35B-A3B`):** ensure at least **~20 GiB of free RAM** before starting the engine (close heavy browsers/apps). Otherwise Strata drops out of CUDA-pinned `ExpertArena` (`0` SSD reads) into SSD streaming fallback and decode speed drops sharply.

## Headline Results (`Qwen4-35B-A3B`, `ctx 131K`, CPU Vision `max_tokens: 512`)

| Build | Prefill ~9.5K | Accept % | Median | Mean | Vision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock `0.1.79` + MTP `s4` (pre-tuning) | 1275.1 | 79.8% | 68.1 | 71.9 | 11.68 s |
| Stock `0.1.79` + 6 SM75 fusions | 1335.5 | **80.8%** | 81.1 | 86.9 | 9.83 s |
| **Patched `0.2.40` (`r2_custom_nokq`)** | **1365.6** | 78.7% | **85.0** | **89.1** | **9.61 s** |

See [`experiments/qwen4-dflash2-sm75/README.md`](experiments/qwen4-dflash2-sm75/README.md) for the full per-task table and recommended profile, and [`experiments/qwen4-dflash2-sm75/results/report.md`](experiments/qwen4-dflash2-sm75/results/report.md) for the complete benchmark archive.

## Companion Repositories

- [sm75-quant-lab](https://github.com/Lotargo/sm75-quant-lab) - public diffusion/encoder benchmarks and tools
- [sm75-quant-studio](https://github.com/Lotargo/sm75-quant-studio) - Windows GUI/CLI converter
- [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) - bit-exact RGB reference
- [Upstream Strata](https://github.com/Niko1221/Strata/tree/715c2c3b1d19d4b87b1a930e20a3286d25765d11)
