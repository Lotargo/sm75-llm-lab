"""Test stacking existing SM75 W4A4 FUSED+ROTATE on top of ComfyUI-Krea2-SM75 + Krea2 Fast (SM75)."""
from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

os.environ["W4A4_EXPERIMENT"] = "rotate"
sys.argv = [sys.argv[0]]
COMFY = Path(os.environ["LOCALAPPDATA"]) / "Comfy-Desktop/ComfyUI-Installs/ComfyUI/ComfyUI"
FUSED_DIR = Path(r"F:\projects\comfyui-performance-lab\runs\krea2-w4a4-fused-20261220")
sys.path.insert(0, str(COMFY))
sys.path.insert(0, str(FUSED_DIR))

logging.basicConfig(level=logging.INFO, format="%(message)s")

import numpy as np
from PIL import Image, ImageDraw
import torch
import comfy.ldm.krea2.model as kmodel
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
import fusion_patch

HERE = Path(__file__).parent
OUT = HERE / "squeeze_renders"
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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Install fusion_patch BEFORE creating the Fast node model clone so attention/mlp hooks wrap cleanly
    fast_mod._ensure_hooks()
    # Note: fusion_patch wraps Attention.forward (setting projection_scope around q,k,v,gate!)
    # and SwiGLU.forward (silu_mul + down_var + projection_scope around gate,up!)
    fusion_patch.install(kmodel)

    node = fast_mod.Krea2FastSM75()
    prev_dir = HERE / "fast_node_renders"

    with torch.inference_mode():
        clip = comfy.sd.load_clip([str(TEXT_ENCODER)], clip_type=comfy.sd.CLIPType.KREA2)
        conds = {k: clip.encode_from_tokens(clip.tokenize(v), return_dict=True)["cond"].detach().cpu() for k, v in PROMPTS.items()}
        del clip
        mm.unload_all_models()
        torch.cuda.empty_cache()

        base_model = comfy.sd.load_diffusion_model(str(DIFFUSION_MODEL))
        fast_model = node.patch(base_model, attn_mode="ck_i8_s2", cache_mode="skip46")[0]
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(VAE_PATH)))
        ksampler = nodes.KSampler()
        vae_dec = nodes.VAEDecode()
        empty_lat = nodes.EmptyLatentImage()

        def run(mdl, pkey, w, h, tag):
            c = conds[pkey]
            lat = empty_lat.generate(w, h, 1)[0]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sampled = ksampler.sample(mdl, SEED, STEPS, CFG, "euler", "simple", [[c, {}]], [[torch.zeros_like(c), {}]], lat, denoise=1.0)[0]
            torch.cuda.synchronize()
            samp_s = time.perf_counter() - t0
            decoded = vae_dec.decode(vae, sampled)[0]
            torch.cuda.synchronize()
            full_s = time.perf_counter() - t0
            arr = (decoded[0].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            Image.fromarray(arr).save(OUT / f"{tag}.png")
            return arr, samp_s, full_s

        # Warmup
        run(fast_model, "fishnet", 896, 1152, "_warm")
        print("Fusion counts after warmup:", fusion_patch.counts, flush=True)

        report = {}
        cases = [
            ("fishnet_1mp", "fishnet", 896, 1152, "fishnet_1mp_sm75_exact.png", "fishnet_1mp_fast_s2_skip46.png"),
            ("seven_blocks_1mp", "seven_blocks", 896, 1152, "seven_blocks_1mp_sm75_exact.png", "seven_blocks_1mp_fast_s2_skip46.png"),
            ("fishnet_2mp", "fishnet", 1232, 1632, "fishnet_2mp_sm75_exact.png", "fishnet_2mp_fast_s2_skip46.png"),
        ]
        prev_m = json.loads((prev_dir / "fast-node-metrics.json").read_text(encoding="utf8"))

        for cname, pkey, w, h, ref_png, prev_png in cases:
            before = dict(fusion_patch.counts)
            arr, samp_s, full_s = run(fast_model, pkey, w, h, cname)
            delta = {k: fusion_patch.counts[k] - before[k] for k in before}
            ref_arr = np.array(Image.open(prev_dir / ref_png).convert("RGB"))
            prev_arr = np.array(Image.open(prev_dir / prev_png).convert("RGB"))
            vs_ref = img_stats(arr, ref_arr)
            vs_prev = img_stats(arr, prev_arr)
            p_s = prev_m[cname]["fast_s2_skip46"]["sample_s"]
            p_f = prev_m[cname]["fast_s2_skip46"]["full_s"]
            e_f = prev_m[cname]["sm75_exact"]["full_s"]
            print(
                f"{cname:<18} sample={samp_s:5.2f}s (prev {p_s:5.2f}s, {samp_s-p_s:+.2f}s) | "
                f"full={full_s:5.2f}s (prev {p_f:5.2f}s, vs exact {e_f:5.2f}s = {(full_s/e_f-1)*100:+.1f}%) | "
                f"vs_exact PSNR={vs_ref['psnr_db']:.2f}dB SSIM={vs_ref['ssim_global']:.4f} | "
                f"vs_prev PSNR={vs_prev['psnr_db']:.2f}dB | delta={delta}",
                flush=True,
            )
            report[cname] = {
                "sample_s": samp_s,
                "full_s": full_s,
                "prev_fast_sample_s": p_s,
                "prev_fast_full_s": p_f,
                "exact_full_s": e_f,
                "vs_exact": vs_ref,
                "vs_prev_fast": vs_prev,
                "fusion_delta": delta,
            }
            # 3-panel contact sheet: exact | fast (no fusion) | fast + fused+rotate
            tw, th = 384, 494
            sheet = Image.new("RGB", (3 * tw + 32, th + 52), (18, 18, 22))
            draw = ImageDraw.Draw(sheet)
            for idx, (lbl, im_arr) in enumerate([
                (f"sm75_exact | {e_f:.2f}s", ref_arr),
                (f"fast_s2_skip46 | {p_f:.2f}s", prev_arr),
                (f"+fused+rotate | {full_s:.2f}s | SSIM {vs_ref['ssim_global']:.3f}", arr),
            ]):
                x = 8 + idx * (tw + 8)
                sheet.paste(Image.fromarray(im_arr).resize((tw, th), Image.Resampling.LANCZOS), (x, 44))
                draw.text((x + 4, 14), lbl, fill=(235, 235, 240))
            sheet.save(OUT / f"sheet_{cname}.png")

        wf = OUT / "_warm.png"
        if wf.exists():
            wf.unlink()
        (OUT / "squeeze-metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        mm.unload_all_models()
        print("DONE ->", OUT / "squeeze-metrics.json", flush=True)


if __name__ == "__main__":
    main()
