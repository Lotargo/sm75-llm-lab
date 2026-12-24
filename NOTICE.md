# Attribution and Third-Party Notices

This repository is licensed under [Apache-2.0](LICENSE) and contains original research scripts, CUDA modules, and measurement JSON/Markdown archives for NVIDIA Turing (SM75). Model weights, checkpoints, LoRAs, and compiled third-party binaries are not distributed here.

## Upstream components and references

- **[Strata](https://github.com/Niko1221/Strata/tree/715c2c3b1d19d4b87b1a930e20a3286d25765d11):** unmodified `elementwise.cu` and `bf16_gemv.cu` primitives, `STRATA_DP4A`, and `strata-gguf` / `strata-plan` references (see `vendor/Strata/LICENSE` in a local checkout).
- **[llama.cpp](https://github.com/ggml-org/llama.cpp/tree/a8c760a84ee9d7b03c67db474e3a5a96582e0760) (MIT):** `Q8_0` baseline GGUF conversion, `ggml-base`, and `gguf-py`.
- **[Agention Gyro](https://gitlab.com/agentionai-group/agention-gyro/-/tree/587a5269848eb07996c9c1433f9ad638604eb4d8):** `Gyro-S` trellis formats and codebook metadata reference used in the experimental `TQK6/7` dense adaptation.
- **comfy-kitchen, PyTorch, and safetensors:** separately installed runtime dependencies used for `ConvRot INT8`/`W4A4` kernels, tensor operations, and serialization.
- **ComfyUI-GGUF conventions:** row-wise `INT8 ConvRot` / `Q8_CR` layout compatibility.
- **Models referenced in benchmarks:** `Qwen3 4B` / `Qwen3-4B-Instruct-2507` / `Qwen3-VL 4B` / `Qwen4-35B-A3B` (Qwen), `Krea 2` / `Moody Krea 2 Mix v4`, and tested community VAEs/LoRAs. All benchmarked weights remain subject to their respective upstream licenses and are excluded from this repository.

## Companion repositories

- [sm75-quant-lab](https://github.com/Lotargo/sm75-quant-lab) - public diffusion/encoder benchmarks, cloud validation, and conversion tools.
- [sm75-quant-studio](https://github.com/Lotargo/sm75-quant-studio) - Windows GUI/CLI converter built on top of these experiments.
- [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) - bit-exact RGB CUDA reference extension for ComfyUI.
