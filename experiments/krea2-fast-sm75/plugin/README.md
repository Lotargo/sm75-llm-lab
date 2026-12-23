# ComfyUI-Krea2-Fast-SM75

Self-contained per-model accelerator node for Krea 2 / Moody v4 on SM75 (RTX 2070 Super / T4).

Leaves stock ComfyUI and `ComfyUI-Krea2-SM75` untouched. Drop **Krea2 Fast (SM75)** between `Load Diffusion Model` (or `LoraLoaderModelOnly`) and `KSampler`.

## Controls

- `attn_mode`:
  - `ck_i8_s2` (default): exact FP16 grouped attention on steps 0-1 (locks composition), `comfy-kitchen` INT8 Hadamard attention on remaining steps.
  - `ck_i8_s3`: FP16 on steps 0-2, INT8 on remaining steps.
  - `ck_i8_s1`: FP16 on step 0, INT8 on remaining steps.
  - `ck_i8_all`: INT8 on all steps (fastest, shifts pose/framing vs FP16 seed).
  - `off`: exact FP16 attention.
- `cache_mode`:
  - `skip46` (default): reuses full 28-block residual on steps 4 and 6 on 8-step schedules.
  - `skip5`: reuses full residual on step 5 on 8-step schedules.
  - `fbc`: adaptive FirstBlockCache for arbitrary step counts (`fbc_threshold=0.15`).
  - `off`: no step caching.
- `w4a4_fusion`:
  - `fused_rotate` (default): shared INT4 quant cache + fused CUDA `silu_mul` + warp-level 16384-wide FHT+INT4 `rotate_quant` (`fused.dll`). Fastest mode (`9.83 s` sampling at 1 MP, `20.31 s` at 2 MP on RTX 2070 Super Mobile).
  - `fused_exact`: shared INT4 quant cache + fused `silu_mul` without FP32 FHT rounding shift.
  - `off`: disable W4A4 fusion hooks.

## Safety fallbacks

- Automatically falls back to exact FP16 attention when `mask` is present (Edit mode), sequence length is below `int8_min_tokens`, `batch_size != 1`, or attention patches are attached.
- Automatically disables step caching when `batch_size != 1` (e.g. `CFG > 1`).
- Fixed `skip46` / `skip5` apply only to 8-step schedules; use `fbc` for longer schedules.
