"""Benchmark baked Moody v4 4-step W4A4 ConvRot with Krea2 Fast (SM75) on 1MP, 7-block, and 2MP."""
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
OUT = HERE / "baked_4step_renders"
MODELS = Path(os.environ["LOCALAPPDATA"]) / "Comfy-Desktop/ComfyUI-Shared/models"
BAKED_MODEL = MODELS / "diffusion_models/moodyKrea2Mix_v40-4step-W4A4-ConvRot-from-BF16.safetensors"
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


def make_sheet(name: str, items: list[tuple[str, Image.Image, str]]) -> None:
    tw, th = 384, 494
    pad, hh = 8, 44
    cols = len(items)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, th + hh + 2 * pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (label, im, note) in enumerate(items):
        x = pad + i * (tw + pad)
        sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (x, hh + pad))
        draw.text((x + 4, 14), f"{label} | {note}", fill=(235, 235, 240))
    sheet.save(OUT / f"sheet_{name}.png")


def make_crop_sheet(name: str, items: list[tuple[str, Image.Image, str]], boxes: dict[str, tuple[int, int, int, int]]) -> None:
    cw, ch = 280, 280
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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    node = fast_mod.Krea2FastSM75()
    prev_dir = HERE / "squeeze_renders"
    exact_dir = HERE / "fast_node_renders"

    with torch.inference_mode():
        clip = comfy.sd.load_clip([str(TEXT_ENCODER)], clip_type=comfy.sd.CLIPType.KREA2)
        conds = {k: clip.encode_from_tokens(clip.tokenize(v), return_dict=True)["cond"].detach().cpu() for k, v in PROMPTS.items()}
        del clip
        mm.unload_all_models()
        torch.cuda.empty_cache()

        base = comfy.sd.load_diffusion_model(str(BAKED_MODEL))
        m_exact = base
        m_s2 = node.patch(base, attn_mode="ck_i8_s2", cache_mode="off", w4a4_fusion="fused_rotate")[0]
        m_all = node.patch(base, attn_mode="ck_i8_all", cache_mode="off", w4a4_fusion="fused_rotate")[0]
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(VAE_PATH)))
        ks, vd, el = nodes.KSampler(), nodes.VAEDecode(), nodes.EmptyLatentImage()

        def run(mdl, pkey, w, h, tag):
            c = conds[pkey]
            lat = el.generate(w, h, 1)[0]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            s = ks.sample(mdl, SEED, 4, CFG, "euler", "simple", [[c, {}]], [[torch.zeros_like(c), {}]], lat, denoise=1.0)[0]
            torch.cuda.synchronize()
            ts = time.perf_counter() - t0
            dec = vd.decode(vae, s)[0]
            torch.cuda.synchronize()
            tf = time.perf_counter() - t0
            arr = (dec[0].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            im = Image.fromarray(arr)
            im.save(OUT / f"{tag}.png")
            return im, arr, ts, tf

        # Warmup
        run(m_s2, "fishnet", 896, 1152, "_warm")
        report = {}

        # 1 MP fishnet
        print("\n=== 1 MP fishnet (4 steps baked) ===", flush=True)
        im_8e = Image.open(exact_dir / "fishnet_1mp_sm75_exact.png").convert("RGB")
        im_8f = Image.open(prev_dir / "fishnet_1mp.png").convert("RGB")
        arr_8e = np.array(im_8e)
        items_1mp = [("8s_exact", im_8e, "18.36s"), ("8s_fast", im_8f, "11.31s")]
        report["fishnet_1mp"] = {}
        for lbl, mdl in (("4s_exact", m_exact), ("4s_fast_s2", m_s2), ("4s_fast_all", m_all)):
            im, arr, ts, tf = run(mdl, "fishnet", 896, 1152, f"fishnet_1mp_{lbl}")
            st = img_stats(arr, arr_8e)
            report["fishnet_1mp"][lbl] = {"sample_s": ts, "full_s": tf, **st}
            items_1mp.append((lbl, im, f"{tf:.2f}s"))
            print(f"  {lbl:<12} sample={ts:5.2f}s full={tf:5.2f}s | vs 8s_exact PSNR={st['psnr_db']:.2f}dB SSIM={st['ssim_global']:.4f}", flush=True)
        make_sheet("fishnet_1mp", items_1mp)
        make_crop_sheet("fishnet_1mp", items_1mp, {
            "eyes_skin": (365, 110, 545, 290),
            "floral_lace": (340, 445, 520, 625),
            "fishnet_mesh": (110, 860, 290, 1040),
        })

        # 1 MP seven_blocks
        print("\n=== 1 MP seven_blocks (4 steps baked) ===", flush=True)
        im_7e = Image.open(exact_dir / "seven_blocks_1mp_sm75_exact.png").convert("RGB")
        im_7f = Image.open(prev_dir / "seven_blocks_1mp.png").convert("RGB")
        items_7b = [("8s_exact", im_7e, "22.43s"), ("8s_fast", im_7f, "13.30s")]
        report["seven_blocks_1mp"] = {}
        for lbl, mdl in (("4s_fast_s2", m_s2), ("4s_fast_all", m_all)):
            im, arr, ts, tf = run(mdl, "seven_blocks", 896, 1152, f"seven_blocks_1mp_{lbl}")
            report["seven_blocks_1mp"][lbl] = {"sample_s": ts, "full_s": tf}
            items_7b.append((lbl, im, f"{tf:.2f}s"))
            print(f"  {lbl:<12} sample={ts:5.2f}s full={tf:5.2f}s", flush=True)
        make_sheet("seven_blocks_1mp", items_7b)

        # 2 MP fishnet
        print("\n=== 2 MP fishnet (1232x1632, 4 steps baked) ===", flush=True)
        im_2e = Image.open(exact_dir / "fishnet_2mp_sm75_exact.png").convert("RGB")
        im_2f = Image.open(prev_dir / "fishnet_2mp.png").convert("RGB")
        items_2mp = [("8s_exact", im_2e, "41.42s"), ("8s_fast", im_2f, "22.47s")]
        report["fishnet_2mp"] = {}
        for lbl, mdl in (("4s_fast_s2", m_s2), ("4s_fast_all", m_all)):
            im, arr, ts, tf = run(mdl, "fishnet", 1232, 1632, f"fishnet_2mp_{lbl}")
            report["fishnet_2mp"][lbl] = {"sample_s": ts, "full_s": tf}
            items_2mp.append((lbl, im, f"{tf:.2f}s"))
            print(f"  {lbl:<12} sample={ts:5.2f}s full={tf:5.2f}s", flush=True)
        make_sheet("fishnet_2mp", items_2mp)

        wp = OUT / "_warm.png"
        if wp.exists():
            wp.unlink()
        (OUT / "baked-4step-metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        mm.unload_all_models()
        print("DONE ->", OUT / "baked-4step-metrics.json", flush=True)


if __name__ == "__main__":
    main()
