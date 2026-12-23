# Krea 2 / Moody v4 Fast Stack on SM75

24 December 2026. Measured on RTX 2070 Super Mobile (8 GiB VRAM, SM75), PyTorch 2.13.0+cu130, comfy-kitchen 0.2.42, ComfyUI 0.47.3.

## Summary

- **Dense CUDA (GGML) vs ConvRot on large-M workloads:** GGML Q4/Q5/Q8 won earlier on M=1 memory-bound LLM decode, but loses by 1.5x-5.8x to native SM75 INT8/W4A4 ConvRot Tensor Core kernels on Moody v4 (M=4074) and Qwen3-VL prefill (M=899).
- **Direct BF16 -> INT8 ConvRot for Qwen3-VL 4B:** Improved all 252/252 quantized matrices vs both author FP8 and previous INT8-from-FP8 (weight rel L2 1.31% vs 2.64% and 2.95%). On a 6-block prompt (587 tokens), Moody v4 render reached 31.64 dB PSNR / MAE 2.33 vs BF16 reference (author FP8: 18.22 dB / MAE 16.95). On a 7-block prompt (899 tokens), 12-tap conditioning rel L2 dropped from 4.12% (FP8) / 4.38% (INT8-from-FP8) to 1.87% (min cosine 0.9923). W4A4 ConvRot on Qwen3-VL exploded to 23.74% weight error and 53.36% conditioning error (95.72% on tap 5).
- **Felldude/Qwen3-VL-4B-Instruct-Uncensored (FP32):** Contains genuine F32 weights in L00-L03, L32-L35, and `embed_tokens` (vision tower untouched). Direct FP32 -> INT8 ConvRot with F32 `embed_tokens` and norms (5.61 GiB) loaded in 1.59 s vs 30.18 s for raw F32 and remained compatible with Moody v4 (pure quantization error 2.19%-3.45% L2 across short/6-block/7-block prompts).
- **6-VAE comparison on one Moody v4 latent (896x1152):** All five fine-tunes kept 0.00% encoder delta (safe for i2i/Edit). Best neutral upgrade: `madebyollin_texture_fix_bf16` (242 MB, 0.428 s decode, gradient energy 4.08 vs base 3.75, MAE 1.04).
- **Krea2 Fast (SM75) per-model ComfyUI node (`plugin/`):** Leaves `ComfyUI-Krea2-SM75` untouched and combines step-hybrid `comfy-kitchen` INT8 Hadamard attention (`ck_i8_s2`), residual step caching (`skip46` on 8-step schedules or adaptive `fbc`), and optional W4A4 fusion (`fused_rotate` / `fused_exact` / `off`). `ck.sol_attn` CUDA requires SM 8.0+ and is unavailable on SM75.

## Moody v4 W4A4 end-to-end timings (8 steps, Euler/simple, CFG 1)

| Scene | `sm75_exact` full | `ck_i8_s2 + skip46` sample / full | `+ FUSED + ROTATE` sample / full | Total reduction |
|---|---:|---:|---:|---:|
| 1 MP portrait (`896x1152`) | 18.36 s | 11.23 / 12.97 s | 9.83 / 11.31 s | -38.4% |
| 1 MP 7-block (`899` tokens) | 22.43 s | 13.70 / 15.33 s | 11.81 / 13.30 s | -40.7% |
| 2 MP portrait (`1232x1632`) | 41.42 s | 23.42 / 25.44 s | 20.31 / 22.47 s | -45.7% |

Step caching (`skip46`, 6 full DiT passes) outperformed naive step reduction to 6 steps: on 7-block scenes `skip46` achieved 20.88 dB / SSIM 0.940 vs 15.62 dB / SSIM 0.808 for 6 steps.

## Layout

- `plugin/`: Self-contained `ComfyUI-Krea2-Fast-SM75` source (`__init__.py`, `fused_ops.py`, `fused.cu`, `README.md`). Place the compiled `fused.dll` alongside `fused_ops.py` in `ComfyUI/custom_nodes/ComfyUI-Krea2-Fast-SM75/`.
- `scripts/`: Conversion, encoding, kernel probing, and paired render scripts.
- `results/`: Machine-readable JSON evidence for all experiments. Model weights, latents, and rendered PNGs remain outside Git.
