# Strata Studio (Portable GUI)

**English** · [Русский](README.ru.md) · [Monorepo root](../README.md) · [Qwen4 SM75 experiment](../experiments/qwen4-dflash2-sm75/README.md)

A portable Windows desktop wrapper for [Strata](https://github.com/Niko1221/Strata) styled after SM75 Quant Studio. Pick compatible models from a ComfyUI-style `models/` directory (packs, single or split GGUFs, dense/embedding overlays, PLE shards, MTP and DFlash2 drafters, expert profiles, and CPU/GPU vision mmproj with `max_tokens` limit), tune flags visually, launch the bundled Strata server with its built-in web chat UI, and copy live configs or SDK snippets for OpenCode, OpenAI/Anthropic clients, Python, TypeScript, and Rust.

Models remain outside the repository and are never bundled.

> [!IMPORTANT]
> **Patched Engine Boundary:** This portable build bundles the **custom-patched Strata SM75 v2 engine** (`0.2.40-sm75-v2` / CLI `0.1.92`, base commit `715c2c3`, CUDA `13.0`, `75-real` for NVIDIA Turing GPUs + [sm75_avx2_qwen4_v2.patch](../experiments/qwen4-dflash2-sm75/patches/sm75_avx2_qwen4_v2.patch)), **not** stock upstream Strata `0.1.79`. Do not assume pointing this UI at an unmodified stock binary will accept every flag or reproduce the measured speeds.
>
> **Windows Power Plan:** Switch Windows to **High Performance** power mode before running CPU-assisted MoE models. Under the default Balanced plan, CPU frequency throttling drops Qwen4-35B-A3B decode throughput from `97.7` down to `83.2-83.7 tok/s` mean.
>
> **Minimum Free RAM (`Qwen4-35B-A3B`):** Ensure at least **~20 GiB of free RAM** is available before launching the server (close heavy browsers/apps). Otherwise the engine falls back from CUDA-pinned `ExpertArena` to SSD streaming and throughput drops sharply.

## Screenshots (Default `minimal` Theme, English)

![Strata Studio Console tab](assets/strata-studio-console.png)

![Strata Studio Model tab](assets/strata-studio-model.png)

![Strata Studio Connect and Code tab](assets/strata-studio-connect.png)

## Defaults & Portability

- **Default theme:** `minimal` (flat matte, low VRAM, zero PNG textures/animations). Other themes can be selected in **Settings**.
- **Default language:** English (`en`), switchable to Russian (`ru`) live in **Settings**.
- **Default profile:** empty/unsaved (`models_dir: ""`). When left empty, Strata Studio automatically uses `./models/` right beside the executable (or source folder) on **any drive or directory**. If you move `models/` elsewhere, pick the custom path in **Models folder** or **Settings**.
- **Portable presets:** bundled profiles in `profiles/` use relative paths only (no hardcoded drive letters or user paths).

## Portable `models/` Layout

Loose files placed directly in the root of `models/` are ignored. Place assets inside the dedicated subfolders:

- `checkpoints/` - main GGUF / `trunk*.gguf` (`--native`)
- `packs/` - Strata pack folders (`index.txt`, `native_experts.txt`, or `dense.bin`)
- `tokenizers/` - tokenizer folders (`tokenizer.json` or `vocab.json`)
- `dense_overlays/` - dense weight overlays (`--native-dense-gguf`)
- `embeddings/` - separate embedding GGUFs (`--embd-gguf`)
- `ple/` - second shards with PLE table (`--ple-gguf`)
- `mtp/` - MTP drafter folders (`--mtp`)
- `dflash2/` - DFlash2 drafter packs (`*.pack`, `--draft-model`)
- `profiles/` - expert routing profiles (`*.bin`, `--expert-profile`)
- `vision/` - vision `mmproj*.gguf` files (`--vision`)

## Run From Source

```powershell
.venv\Scripts\python.exe studio.py
```

## Build Portable Bundle

```powershell
pwsh -NoProfile -File package.ps1
```

Output is written to `dist/Strata Studio/` with an empty `models/<category>/` structure and bundled `profiles/*.json`. By default `package.ps1` reads from the sibling monorepo paths (`../vendor/Strata/terminal`, `../work/q4study/q4-lite`, `../vendor/Strata/LICENSE`); override them with `STRATA_TERMINAL_DIR`, `STRATA_ENGINE_DIR`, and `STRATA_LICENSE_FILE`.

## Tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```
