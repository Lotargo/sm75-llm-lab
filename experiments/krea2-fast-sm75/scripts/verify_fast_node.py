"""End-to-end verification & benchmark of ComfyUI-Krea2-SM75 + ComfyUI-Krea2-Fast-SM75 together."""
from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

sys.argv = [sys.argv[0]]
COMFY = Path(os.environ["LOCALAPPDATA"]) / "Comfy-Desktop/ComfyUI-Installs/ComfyUI/ComfyUI"
sys.path.insert(0, str(COMFY))

logging.basicConfig(level=logging.INFO, format="%(message)s")

import numpy as np
from PIL import Image, ImageDraw
import torch
import comfy.ldm.krea2.model as kmodel
import comfy.model_management as mm
import comfy.sd
import comfy.utils
import nodes

# Load both real custom_nodes packages in the same order ComfyUI Desktop loads them
def load_pkg(name: str, pkg_dir: Path):
    init = pkg_dir / "__init__.py"
    spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[str(pkg_dir)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

CN = COMFY / "custom_nodes"
sm75_mod = load_pkg("krea2_sm75_pkg", CN / "ComfyUI-Krea2-SM75")
fast_mod = load_pkg("krea2_fast_sm75_pkg", CN / "ComfyUI-Krea2-Fast-SM75")

HERE = Path(__file__).parent
OUT = HERE / "fast_node_renders"
MODELS = Path(os.environ["LOCALAPPDATA"]) / "Comfy-Desktop/ComfyUI-Shared/models"
DIFFUSION_MODEL = MODELS / "diffusion_models/moodyKrea2Mix_v40-W4A4-ConvRot-from-BF16.safetensors"
TEXT_ENCODER = MODELS / "text_encoders/qwen3vl_4b-INT8-ConvRot-from-BF16.safetensors"
VAE_PATH = MODELS / "vae/madebyollin_texture_fix_bf16.safetensors"

SEED, STEPS, CFG = 27001, 8, 1.0
PROMPTS = {
    "fishnet": (
        "High-fashion editorial photograph, 85 mm lens, natural moody window light from camera-left with deep rich shadows on the right. "
        "One adult woman seated on a dark walnut stool in a dim studio, full three-quarter portrait from head to mid-calf. "
        "She has fair natural skin with fine visible pores, light freckles across her nose, detailed eyelashes, dark brown hair with loose fine strands catching the side light, and calm confident eyes looking into the camera. "
        "She wears a tailored black silk slip dress trimmed with delicate fine floral black lace along the neckline, sheer black fine-mesh fishnet stockings clearly showing every tiny diamond thread across her thighs and knees, and thin matte leather straps. "
        "Background is a softly out-of-focus dark plaster wall with smooth shadow falloff. Crisp photographic film grain, realistic fabric weaves, no airbrushing, sharp focus on her eyes, skin texture, lace edge, and fishnet mesh."
    ),
    "seven_blocks": json.loads((HERE / "prompts.json").read_text(encoding="utf8"))["seven_blocks"],
}


def img_stats(cand: np.ndarray, ref: np.ndarray) -> dict:
    c, r = cand.astype(np.float32), ref.astype(np.float32)
    d = c - r
    mae = float(np.abs(d).mean())
    mse = float(np.square(d).mean())
    psnr = float("inf") if mse == 0 else 20.0 * math.log10(255.0 / math.sqrt(mse))
    cl, rl = c.mean(axis=-1), r.mean(axis=-1)
    mc, mr = float(cl.mean()), float(rl.mean())
    vc, vr = float(cl.var()), float(rl.var())
    cov = float(((cl - mc) * (rl - mr)).mean())
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * mc * mr + c1) * (2 * cov + c2)) / ((mc**2 + mr**2 + c1) * (vc + vr + c2))
    return {"mae_u8": mae, "psnr_db": psnr, "ssim_global": ssim}


def make_sheet(name: str, items: list[tuple[str, Image.Image, dict]]) -> None:
    tw, th = 384, 494
    pad, hh = 8, 44
    cols = len(items)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, th + hh + 2 * pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (label, im, s) in enumerate(items):
        x = pad + i * (tw + pad)
        sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (x, hh + pad))
        ps = "EXACT" if s["mae_u8"] == 0 else f"{s['psnr_db']:.1f}dB SSIM {s['ssim_global']:.3f}"
        draw.text((x + 4, 14), f"{label} | {s['full_s']:.2f}s | {ps}", fill=(235, 235, 240))
    sheet.save(OUT / f"sheet_{name}.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    node = fast_mod.Krea2FastSM75()
    with torch.inference_mode():
        clip = comfy.sd.load_clip([str(TEXT_ENCODER)], clip_type=comfy.sd.CLIPType.KREA2)
        conds = {k: clip.encode_from_tokens(clip.tokenize(v), return_dict=True)["cond"].detach().cpu() for k, v in PROMPTS.items()}
        del clip
        mm.unload_all_models()
        torch.cuda.empty_cache()

        base_model = comfy.sd.load_diffusion_model(str(DIFFUSION_MODEL))
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(VAE_PATH)))
        ksampler = nodes.KSampler()
        vae_dec = nodes.VAEDecode()
        empty_lat = nodes.EmptyLatentImage()

        def run_case(model, prompt_key, w, h, tag):
            c = conds[prompt_key]
            pos, neg = [[c, {}]], [[torch.zeros_like(c), {}]]
            lat = empty_lat.generate(w, h, 1)[0]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sampled = ksampler.sample(model, SEED, STEPS, CFG, "euler", "simple", pos, neg, lat, denoise=1.0)[0]
            torch.cuda.synchronize()
            samp_s = time.perf_counter() - t0
            decoded = vae_dec.decode(vae, sampled)[0]
            torch.cuda.synchronize()
            full_s = time.perf_counter() - t0
            arr = (decoded[0].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            im = Image.fromarray(arr)
            im.save(OUT / f"{tag}.png")
            return im, arr, {"sample_s": samp_s, "full_s": full_s}

        # Warmup both base SM75 and Fast node (triggers block_patch & grouped verification once)
        print("=== Warmup ===", flush=True)
        run_case(base_model, "fishnet", 896, 1152, "_warm_base")
        fast_default = node.patch(base_model, attn_mode="ck_i8_s2", cache_mode="skip46")[0]
        fast_nocache = node.patch(base_model, attn_mode="ck_i8_s2", cache_mode="off")[0]
        fast_fbc = node.patch(base_model, attn_mode="ck_i8_s2", cache_mode="fbc", fbc_threshold=0.15)[0]
        run_case(fast_default, "fishnet", 896, 1152, "_warm_fast")

        report = {}

        # Case 1: 1 MP fishnet (all 4 modes)
        print("\n=== fishnet 896x1152 (SM75 + Fast node) ===", flush=True)
        cases = [
            ("sm75_exact", base_model),
            ("fast_s2_off", fast_nocache),
            ("fast_s2_skip46", fast_default),
            ("fast_s2_fbc15", fast_fbc),
        ]
        items, ref = [], None
        report["fishnet_1mp"] = {}
        for lbl, mdl in cases:
            im, arr, t = run_case(mdl, "fishnet", 896, 1152, f"fishnet_1mp_{lbl}")
            if ref is None:
                ref = arr
            s = {**t, **img_stats(arr, ref)}
            report["fishnet_1mp"][lbl] = s
            items.append((lbl, im, s))
            print(f"  {lbl:<16} sample={s['sample_s']:5.2f}s full={s['full_s']:5.2f}s | PSNR={s['psnr_db']:5.2f}dB MAE={s['mae_u8']:5.2f} SSIM={s['ssim_global']:.4f}", flush=True)
        make_sheet("fishnet_1mp", items)

        # Case 2: 1 MP seven_blocks
        print("\n=== seven_blocks 896x1152 ===", flush=True)
        items, ref = [], None
        report["seven_blocks_1mp"] = {}
        for lbl, mdl in (("sm75_exact", base_model), ("fast_s2_skip46", fast_default)):
            im, arr, t = run_case(mdl, "seven_blocks", 896, 1152, f"seven_blocks_1mp_{lbl}")
            if ref is None:
                ref = arr
            s = {**t, **img_stats(arr, ref)}
            report["seven_blocks_1mp"][lbl] = s
            items.append((lbl, im, s))
            print(f"  {lbl:<16} sample={s['sample_s']:5.2f}s full={s['full_s']:5.2f}s | PSNR={s['psnr_db']:5.2f}dB MAE={s['mae_u8']:5.2f} SSIM={s['ssim_global']:.4f}", flush=True)
        make_sheet("seven_blocks_1mp", items)

        # Case 3: 2 MP fishnet (1232x1632)
        print("\n=== fishnet 1232x1632 (2 MP) ===", flush=True)
        items, ref = [], None
        report["fishnet_2mp"] = {}
        for lbl, mdl in (("sm75_exact", base_model), ("fast_s2_skip46", fast_default)):
            im, arr, t = run_case(mdl, "fishnet", 1232, 1632, f"fishnet_2mp_{lbl}")
            if ref is None:
                ref = arr
            s = {**t, **img_stats(arr, ref)}
            report["fishnet_2mp"][lbl] = s
            items.append((lbl, im, s))
            print(f"  {lbl:<16} sample={s['sample_s']:5.2f}s full={s['full_s']:5.2f}s | PSNR={s['psnr_db']:5.2f}dB MAE={s['mae_u8']:5.2f} SSIM={s['ssim_global']:.4f}", flush=True)
        make_sheet("fishnet_2mp", items)

        # Case 4: Verify Edit mask fallback routes strictly to FP16
        attn_mod = base_model.model.diffusion_model.blocks[0].attn
        fake_st = {"int8_from": 0, "step": 5, "int8_min_tokens": 2048, "int8_attn_calls": 0, "fp16_attn_calls": 0}
        # Dummy tensor shape check only: ensure mask != None increments fp16_attn_calls and skips ck_int8
        try:
            x_d = torch.zeros(1, 2048, 6144, device="cuda", dtype=torch.float16)
            m_d = torch.zeros(1, 1, 2048, 2048, device="cuda", dtype=torch.float16)
            kmodel.Attention.forward(attn_mod, x_d, freqs=None, mask=m_d, transformer_options={fast_mod._ACTIVE_STATE_KEY: fake_st})
        except Exception:
            pass
        assert fake_st["int8_attn_calls"] == 0 and fake_st["fp16_attn_calls"] == 1, fake_st
        print("\nEdit mask fallback check: PASS", fake_st, flush=True)

        # Remove temporary warmup PNGs
        for wf in ("_warm_base.png", "_warm_fast.png"):
            p = OUT / wf
            if p.exists():
                p.unlink()

        (OUT / "fast-node-metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        mm.unload_all_models()
        print("DONE ->", OUT / "fast-node-metrics.json", flush=True)


if __name__ == "__main__":
    main()
