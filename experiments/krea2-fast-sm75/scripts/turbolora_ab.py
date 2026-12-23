"""Compare lvladikov Krea2-Turbo Distill LoRAs (4-step, 3-step, 2-step) on Moody v4 W4A4 + Krea2 Fast (SM75)."""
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
import comfy.model_management as mm
import comfy.sd
import comfy.utils
import nodes

def load_pkg(name: str, pkg_dir: Path):
    spec = importlib.util.spec_from_file_location(name, pkg_dir / "__init__.py", submodule_search_locations=[str(pkg_dir)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

CN = COMFY / "custom_nodes"
sm75_mod = load_pkg("krea2_sm75_pkg", CN / "ComfyUI-Krea2-SM75")
fast_mod = load_pkg("krea2_fast_sm75_pkg", CN / "ComfyUI-Krea2-Fast-SM75")

HERE = Path(__file__).parent
OUT = HERE / "turbolora_renders"
LORAS = Path(__file__).resolve().parents[2] / "models/loras-test"
MODELS = Path(os.environ["LOCALAPPDATA"]) / "Comfy-Desktop/ComfyUI-Shared/models"
DIFFUSION_MODEL = MODELS / "diffusion_models/moodyKrea2Mix_v40-W4A4-ConvRot-from-BF16.safetensors"
TEXT_ENCODER = MODELS / "text_encoders/qwen3vl_4b-INT8-ConvRot-from-BF16.safetensors"
VAE_PATH = MODELS / "vae/madebyollin_texture_fix_bf16.safetensors"

SEED, CFG = 27001, 1.0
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

# (label, steps, lora_file, strength, use_fast_node, attn_mode, cache_mode)
CASES = [
    ("8s_exact", 8, None, 0.0, False, None, None),
    ("8s_fast", 8, None, 0.0, True, "ck_i8_s2", "skip46"),
    ("4s_nolora", 4, None, 0.0, True, "ck_i8_s2", "off"),
    ("4s_lora10", 4, "krea2_turbo_4step_comfyui.safetensors", 1.0, True, "ck_i8_s2", "off"),
    ("4s_lora075", 4, "krea2_turbo_4step_comfyui.safetensors", 0.75, True, "ck_i8_s2", "off"),
    ("3s_lora10", 3, "krea2_turbo_3step_comfyui.safetensors", 1.0, True, "ck_i8_s2", "off"),
    ("2s_lora10", 2, "krea2_turbo_2step_comfyui.safetensors", 1.0, True, "ck_i8_s2", "off"),
]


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


def grad_energy(arr: np.ndarray) -> float:
    g = arr.astype(np.float32).mean(axis=-1)
    gx = g[:, 1:] - g[:, :-1]
    gy = g[1:, :] - g[:-1, :]
    return float(np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2).mean())


def make_sheet(name: str, items: list[tuple[str, Image.Image, dict]]) -> None:
    tw, th = 310, 398
    pad, hh = 8, 46
    cols = len(items)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, th + hh + 2 * pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (label, im, s) in enumerate(items):
        x = pad + i * (tw + pad)
        sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (x, hh + pad))
        ps = "REF" if s["mae_u8"] == 0 else f"SSIM {s['ssim_global']:.3f}"
        draw.text((x + 4, 14), f"{label} | {s['full_s']:.2f}s | {ps}", fill=(235, 235, 240))
    sheet.save(OUT / f"sheet_{name}.png")


def make_crop_sheet(name: str, items: list[tuple[str, Image.Image, dict]], boxes: dict[str, tuple[int, int, int, int]]) -> None:
    cw, ch = 256, 256
    pad, hh = 8, 30
    cols = len(items)
    rows = len(boxes)
    sheet = Image.new("RGB", (cols * cw + (cols + 1) * pad, rows * (ch + hh) + (rows + 1) * pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for r_idx, (cname, box) in enumerate(boxes.items()):
        y = pad + r_idx * (ch + hh + pad)
        for c_idx, (label, im, _) in enumerate(items):
            x = pad + c_idx * (cw + pad)
            sheet.paste(im.crop(box).resize((cw, ch), Image.Resampling.NEAREST), (x, y + hh))
            draw.text((x + 4, y + 8), f"{label} ({cname})", fill=(235, 235, 240))
    sheet.save(OUT / f"sheet_crops_{name}.png")


def apply_lora(base_model, lora_path: Path, strength: float):
    lora_sd = comfy.utils.load_torch_file(str(lora_path), safe_load=True)
    m, _ = comfy.sd.load_lora_for_models(base_model, None, lora_sd, strength, 0)
    return m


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
        lat = nodes.EmptyLatentImage().generate(896, 1152, 1)[0]

        models_built = {}
        for label, steps, lfile, strength, use_fast, am, cm in CASES:
            mdl = base_model if lfile is None else apply_lora(base_model, LORAS / lfile, strength)
            if use_fast:
                mdl = node.patch(mdl, attn_mode=am, cache_mode=cm, w4a4_fusion="fused_rotate")[0]
            models_built[label] = mdl

        # Warmup once on base exact and 4s lora
        c0 = conds["fishnet"]
        ksampler.sample(models_built["8s_exact"], SEED, 2, CFG, "euler", "simple", [[c0, {}]], [[torch.zeros_like(c0), {}]], lat, denoise=1.0)
        ksampler.sample(models_built["4s_lora10"], SEED, 2, CFG, "euler", "simple", [[c0, {}]], [[torch.zeros_like(c0), {}]], lat, denoise=1.0)
        torch.cuda.synchronize()

        report = {}
        for pkey in ("fishnet", "seven_blocks"):
            print(f"\n=== {pkey} (896x1152) ===", flush=True)
            c = conds[pkey]
            pos, neg = [[c, {}]], [[torch.zeros_like(c), {}]]
            items, ref = [], None
            report[pkey] = {}
            for label, steps, *_ in CASES:
                mdl = models_built[label]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                sampled = ksampler.sample(mdl, SEED, steps, CFG, "euler", "simple", pos, neg, lat, denoise=1.0)[0]
                torch.cuda.synchronize()
                samp_s = time.perf_counter() - t0
                decoded = vae_dec.decode(vae, sampled)[0]
                torch.cuda.synchronize()
                full_s = time.perf_counter() - t0
                arr = (decoded[0].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                im = Image.fromarray(arr)
                im.save(OUT / f"{pkey}_{label}.png")
                if ref is None:
                    ref = arr
                s = {"steps": steps, "sample_s": samp_s, "full_s": full_s, "grad": grad_energy(arr), **img_stats(arr, ref)}
                report[pkey][label] = s
                items.append((label, im, s))
                print(
                    f"  {label:<11} {steps}s | sample={samp_s:5.2f}s full={full_s:5.2f}s | "
                    f"grad={s['grad']:4.2f} | PSNR={s['psnr_db']:5.2f}dB MAE={s['mae_u8']:5.2f} SSIM={s['ssim_global']:.4f}",
                    flush=True,
                )
            make_sheet(pkey, items)
            if pkey == "fishnet":
                make_crop_sheet(pkey, items, {
                    "eyes_skin": (365, 110, 545, 290),
                    "floral_lace": (340, 445, 520, 625),
                    "fishnet_mesh": (110, 860, 290, 1040),
                })

        (OUT / "turbolora-metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        mm.unload_all_models()
        print("\nDONE ->", OUT / "turbolora-metrics.json", flush=True)


if __name__ == "__main__":
    main()
