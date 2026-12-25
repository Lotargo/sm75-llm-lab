# Strata Forge (Portable Model Converter)

**English** · [Русский](README.ru.md) · [Monorepo root](../README.md)

An offline, streaming mixed-precision model converter, quantizer, and inspector for Windows. Works with both **LLM / MoE models** (`.gguf`) and **diffusion models / text encoders** (native ComfyUI ConvRot `.safetensors`), all controllable from a clean desktop GUI without editing JSON or CLI flags.

- **LLM / MoE -> `.gguf`:** runs locally on CPU via bundled `ggml-base.dll` from `llama.cpp` (no PyTorch or CUDA required for native architectures).
- **Diffusion & encoders -> `.safetensors`:** produces native ComfyUI ConvRot checkpoints (`INT8 ConvRot`, `W4A4 ConvRot`, `FP16`, `BF16`) with optional FP32 LoRA baking for instant ComfyUI startup without GGUF load lag (uses a local Python environment with `torch` and `safetensors`).

Models are never bundled.

## Screenshots (Default `minimal` Theme, English)

![Strata Forge Convert tab](assets/strata-forge-convert.png)

![Strata Forge Verify tab](assets/strata-forge-verify.png)

## Defaults & Portability

- **Default theme:** `minimal` (flat matte console, low VRAM, software OpenGL, zero PNG textures/animations). Switch between all 6 themes (`Minimal`, `Dark`, `Light`, `MAGI`, `EVA-01`, `EVA-02`) live in the header or **Settings**.
- **Default language:** English (`en`), switchable to Russian (`ru`) live in **Settings**.
- **Portable bundle:** `dist/Strata Forge/` is self-contained and can be moved to any drive or folder. Settings are stored locally in `converter_settings.json` next to `Strata Forge.exe`, and `ggml-base.dll` + built-in presets in `profiles/` are resolved automatically.

## User Guide

### Launch and Load a Model

1. Run `Strata Forge.exe` (or start from source).
2. Drag and drop a model anywhere onto the window, or click **Model folder** / **File**:
   - **Hugging Face folder** (containing `config.json` and `.safetensors` shards)
   - **Unquantized `.gguf` file** (BF16 / F16 / F32)
   - **Standalone diffusion or encoder `.safetensors`** (Krea 2, SDXL, SD 1.5, WAN 2.1 / 2.2, Qwen3-VL / CLIP encoders)
3. The **Model** card immediately displays detected architecture, layers, dimensions, MoE experts, source size, and any compatibility notices.

### Converting LLMs & MoE Models to `.gguf`

1. Pick a preset in **Precision & profile** (for example `gyro-s-v1`, `q4-k-m`, `q5-k-m`, `q6-k-balanced`, `q8-0-high`, `iq4-xs-compact`, `qwen4-moe-mixed`, or `f16-unquantized`).
2. Optionally fine-tune individual tensor groups (`Embeddings`, `Output head`, `Attention`, `FFN`, `MoE experts`, `Normalizations`) via dropdowns, or expand **Layer rules** to override specific layers (e.g. `first-2,last-2,even`).
3. To unlock `IQ2_*` / `IQ3_*` types, load an existing `llama.cpp` `.imatrix` or `.dat` file in **Importance matrix**.
4. Check **Live plan** for predicted output size, compression ratio, free disk space, and any automatic block-width fallbacks. Open the **Tensors** tab to inspect or filter every tensor before writing.
5. Choose the output path (or leave **Auto: next to source model**) and overwrite policy (`Stop (safe)`, `Auto-rename`, or `Overwrite`), then click **Convert**.
6. **Exotic HF architectures (e.g. Qwen4-MoE):** if a Hugging Face folder needs `llama.cpp`'s converter first, Strata Forge shows a one-click **Convert via llama.cpp bridge** button to create a BF16 `.gguf` and load it automatically for quantization.

### Converting Diffusion & Encoders to `.safetensors` (ComfyUI ConvRot)

1. Drop a standalone diffusion or encoder `.safetensors` file into the window. The left panel automatically switches to **Diffusion / Encoder (Safetensors ConvRot)**.
2. Choose the target format:
   - `INT8 ConvRot` - recommended high-quality 8-bit Hadamard quantization (~1.5x-2x smaller, fast load in ComfyUI)
   - `W4A4 ConvRot` - compact 4-bit quantization (~3.5x smaller)
   - `FP16` / `BF16` - clean half-precision conversion
3. Pick **Device** (`Auto (CUDA -> CPU)`, `CUDA`, or `CPU`).
4. For full SDXL checkpoints, keep **Preserve CLIP & VAE bit-exact** checked (default) so text encoders and VAE remain untouched.
5. Optionally select a ComfyUI LoRA `.safetensors` and merge strength to bake it in FP32 before quantization.
6. Check **Live plan** and click **Convert**.

### Verifying Converted Files

1. Open the **Verify** tab and drop any `.gguf` or `.safetensors` file (or click **Browse**).
2. Leave **Verification mode** on `Auto (manifest -> structure)` to validate against the sidecar `.json` manifest created during conversion, or check structure / active profile / SHA-256 independently.
3. Click **Verify file** to confirm tensor headers, types, alignment, and checksums.

## Supported Architectures & Types

- **Native HF -> GGUF (zero intermediate file):** Llama, Mistral, Qwen2, Qwen2-MoE, Qwen3, Qwen3-MoE, Gemma 2, Gemma 3, Phi-3 (with automatic Q/K RoPE permutation, Gemma RMSNorm +1.0 shift, MoE 3D expert stacking, and pure-Python BPE / SentencePiece tokenizer parsing).
- **Any unquantized GGUF v3 input:** architecture-agnostic quantization including 3D MoE experts and vision `mmproj` files.
- **GGML quantization types:** `F32`, `F16`, `BF16`, `Q8_0`, `Q6_K`, `Q5_K`, `Q5_1`, `Q5_0`, `Q4_K`, `Q4_1`, `Q4_0`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `Q3_K`, `Q2_K`, plus imatrix-gated `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`.
- **Diffusion / Encoder Safetensors:** Krea 2 (BF16/FP16/FP8/scaled FP8), SDXL, SD 1.5, WAN 2.1 / 2.2, Qwen3-VL / CLIP text encoders.

## Command-Line Interface (`strata-forge.exe`)

The portable bundle also includes `strata-forge.exe` for scripting and automation:

```powershell
# Inspect any model (HF folder, GGUF, or safetensors)
.\strata-forge.exe --inspect "models\MyModel"

# Preview conversion plan without writing
.\strata-forge.exe --plan "models\MyModel" --profile .\profiles\q4-k-m.json

# Quantize LLM to GGUF (with optional imatrix)
.\strata-forge.exe "models\MyModel" "models\MyModel-q4km.gguf" --profile .\profiles\q4-k-m.json --threads 6
.\strata-forge.exe "models\MyModel.gguf" --profile .\profiles\iq4-xs-compact.json --imatrix .\model.imatrix

# Quantize diffusion checkpoint to ComfyUI ConvRot .safetensors
.\strata-forge.exe "models\sdxl.safetensors" --safetensors-format int8_convrot --device auto

# Verify a GGUF or .safetensors output
.\strata-forge.exe --verify "models\MyModel-q4km.gguf"
```

Pass `--json-events` for machine-readable JSON Lines progress output. Legacy `dense.py` remains available as a compatible CLI shim.

## Run From Source

```powershell
..\strata-studio\.venv\Scripts\python.exe gui.py
```

## Build Portable Bundle

```powershell
pwsh -NoProfile -File package.ps1
```

Output is written to `dist/Strata Forge/` containing `Strata Forge.exe`, `strata-forge.exe`, `ggml-base.dll`, built-in `profiles/`, `assets/`, `gguf_forge/`, licenses, and docs. To rebuild `ggml-base.dll` from `vendor/llama.cpp`, run `build-lib.ps1` first.

## Tests

```powershell
$env:DENSE_GGML = "$PWD\..\work\dense-ggml\bin\ggml-base.dll"
..\.venv\Scripts\python.exe -m unittest discover -s . -p "test_*.py" -v
```
