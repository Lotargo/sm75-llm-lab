"""Benchmark comfy-kitchen INT8 attention (full + step-hybrid) vs SM75 FP16 & stock SDPA on Moody v4 W4A4."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

sys.argv = [sys.argv[0]]
COMFY = Path(os.environ["LOCALAPPDATA"]) / "Comfy-Desktop/ComfyUI-Installs/ComfyUI/ComfyUI"
sys.path.insert(0, str(COMFY))
sys.path.insert(0, r"F:\projects\ComfyUI-Krea2-SM75")

import numpy as np
from PIL import Image, ImageDraw
import torch
import comfy_kitchen as ck
import comfy.ldm.flux.math as rope
import comfy.ldm.krea2.model as kmodel
import comfy.ldm.modules.attention as cattn
import comfy.model_management as mm
import comfy.sd
import comfy.utils
import nodes

# Load ComfyUI-Krea2-SM75 edge_ops and grouped directly without triggering __init__ patch
import edge_ops
import grouped

HERE = Path(__file__).parent
OUT = HERE / "attention_renders"
MODELS = Path(os.environ["LOCALAPPDATA"]) / "Comfy-Desktop/ComfyUI-Shared/models"
DIFFUSION_MODEL = MODELS / "diffusion_models/moodyKrea2Mix_v40-W4A4-ConvRot-from-BF16.safetensors"
TEXT_ENCODER = MODELS / "text_encoders/qwen3vl_4b-INT8-ConvRot-from-BF16.safetensors"
VAE_PATH = MODELS / "vae/madebyollin_texture_fix_bf16.safetensors"

WIDTH, HEIGHT = 896, 1152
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

# (label, int8_start_step): None = never INT8
MODES = [
    ("stock_sdpa", None, "sdpa"),
    ("sm75_fp16", None, "sm75"),
    ("ck_i8_all", 0, "ck"),
    ("ck_i8_s1", 1, "ck"),
    ("ck_i8_s2", 2, "ck"),
    ("ck_i8_s3", 3, "ck"),
]


def img_stats(cand: np.ndarray, ref: np.ndarray) -> dict:
    c = cand.astype(np.float32)
    r = ref.astype(np.float32)
    d = c - r
    mae = float(np.abs(d).mean())
    mse = float(np.square(d).mean())
    psnr = float("inf") if mse == 0 else 20.0 * math.log10(255.0 / math.sqrt(mse))
    # Simple global luminance SSIM approximation for quick ranking
    cl = c.mean(axis=-1)
    rl = r.mean(axis=-1)
    mc, mr = float(cl.mean()), float(rl.mean())
    vc, vr = float(cl.var()), float(rl.var())
    cov = float(((cl - mc) * (rl - mr)).mean())
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim_global = ((2 * mc * mr + c1) * (2 * cov + c2)) / ((mc**2 + mr**2 + c1) * (vc + vr + c2))
    return {"mae_u8": mae, "psnr_db": psnr, "ssim_global": ssim_global}


def make_sheet(name: str, imgs: dict[str, Image.Image], stats: dict[str, dict]) -> None:
    tw, th = 336, 432
    pad, hh = 8, 46
    cols = len(MODES)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, th + hh + 2 * pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (label, _, _) in enumerate(MODES):
        x = pad + i * (tw + pad)
        sheet.paste(imgs[label].resize((tw, th), Image.Resampling.LANCZOS), (x, hh + pad))
        s = stats[label]
        ps = "EXACT" if s["mae_u8"] == 0 else f"{s['psnr_db']:.1f}dB MAE {s['mae_u8']:.1f}"
        draw.text((x + 4, 14), f"{label} | {s['sample_s']:.2f}s | {ps}", fill=(235, 235, 240))
    sheet.save(OUT / f"sheet_attn_{name}.png")


def make_crop_sheet(name: str, imgs: dict[str, Image.Image], boxes: dict[str, tuple[int, int, int, int]]) -> None:
    cw, ch = 280, 280
    pad, hh = 8, 32
    cols = len(MODES)
    rows = len(boxes)
    sheet = Image.new("RGB", (cols * cw + (cols + 1) * pad, rows * (ch + hh) + (rows + 1) * pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for r_idx, (cname, box) in enumerate(boxes.items()):
        y = pad + r_idx * (ch + hh + pad)
        for c_idx, (label, _, _) in enumerate(MODES):
            x = pad + c_idx * (cw + pad)
            crop = imgs[label].crop(box).resize((cw, ch), Image.Resampling.NEAREST)
            sheet.paste(crop, (x, y + hh))
            draw.text((x + 4, y + 8), f"{label} ({cname})", fill=(235, 235, 240))
    sheet.save(OUT / f"sheet_attn_crops_{name}.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    conds = {}
    with torch.inference_mode():
        clip = comfy.sd.load_clip([str(TEXT_ENCODER)], clip_type=comfy.sd.CLIPType.KREA2)
        for pname, ptxt in PROMPTS.items():
            tok = clip.tokenize(ptxt)
            conds[pname] = clip.encode_from_tokens(tok, return_dict=True)["cond"].detach().cpu()
        del clip
        mm.unload_all_models()
        torch.cuda.empty_cache()
        print("Encoded prompts:", {k: list(v.shape) for k, v in conds.items()}, flush=True)

        model = comfy.sd.load_diffusion_model(str(DIFFUSION_MODEL))
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(VAE_PATH)))
        latent_template = nodes.EmptyLatentImage().generate(WIDTH, HEIGHT, 1)[0]
        ksampler = nodes.KSampler()
        vae_decoder = nodes.VAEDecode()

        old_attn_forward = kmodel.Attention.forward
        state = {"backend": "sdpa", "int8_from": None, "calls": 0, "int8_calls": 0, "fp16_calls": 0, "n_seen": set()}

        def project(x, norm, freqs):
            scale = mm.cast_to(norm.scale, device=x.device, dtype=torch.float32) + 1.0
            return edge_ops.norm_rope(x, scale, freqs, norm.eps, 1)

        def patched_forward(self, x, freqs=None, mask=None, transformer_options=None):
            opts = {} if transformer_options is None else transformer_options
            backend = state["backend"]
            if backend == "sdpa" or x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != 6144 or x.shape[1] < 2048 or mask is not None:
                return old_attn_forward(self, x, freqs, mask, opts)
            n = x.shape[1]
            step_idx = state["calls"] // 28
            state["calls"] += 1
            state["n_seen"].add(n)
            use_ck = backend == "ck" and state["int8_from"] is not None and step_idx >= state["int8_from"]
            q0, k0, v, g = self.wq(x), self.wk(x), self.wv(x), self.gate(x)
            v = v.view(1, n, 12, 128).transpose(1, 2)
            q = project(q0, self.qknorm.qnorm, freqs)
            k = project(k0, self.qknorm.knorm, freqs)
            del q0, k0
            if use_ck:
                out = ck.int8_attention(q, k, v.contiguous()).transpose(1, 2).reshape(1, n, 6144).contiguous()
                state["int8_calls"] += 1
            else:
                out = grouped.attention(q, k, v, None)
                state["fp16_calls"] += 1
            del q, k, v
            out = edge_ops.apply_gate(out, g)
            return self.wo(out)

        kmodel.Attention.forward = patched_forward

        # Warm up both sm75 and ck paths once so timings reflect hot execution
        print("Warming up...", flush=True)
        for w_backend, w_from in (("sdpa", None), ("sm75", None), ("ck", 0)):
            state.update({"backend": w_backend, "int8_from": w_from, "calls": 0, "int8_calls": 0, "fp16_calls": 0, "n_seen": set()})
            c = conds["fishnet"]
            _ = ksampler.sample(model, SEED, 2, CFG, "euler", "simple", [[c, {}]], [[torch.zeros_like(c), {}]], latent_template, denoise=1.0)
            torch.cuda.synchronize()
        print("Warmup done.", flush=True)

        report = {"model": DIFFUSION_MODEL.name, "text_encoder": TEXT_ENCODER.name, "vae": VAE_PATH.name, "size": [WIDTH, HEIGHT], "steps": STEPS, "seed": SEED, "prompts": {}}
        for pname in PROMPTS:
            print(f"\n=== {pname} ===", flush=True)
            c = conds[pname]
            pos = [[c, {}]]
            neg = [[torch.zeros_like(c), {}]]
            imgs: dict[str, Image.Image] = {}
            arrays: dict[str, np.ndarray] = {}
            pstats: dict[str, dict] = {}
            for label, i8_from, backend in MODES:
                state.update({"backend": backend, "int8_from": i8_from, "calls": 0, "int8_calls": 0, "fp16_calls": 0, "n_seen": set()})
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                sampled = ksampler.sample(model, SEED, STEPS, CFG, "euler", "simple", pos, neg, latent_template, denoise=1.0)[0]
                torch.cuda.synchronize()
                sample_s = time.perf_counter() - t0
                decoded = vae_decoder.decode(vae, sampled)[0]
                arr = (decoded[0].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                im = Image.fromarray(arr)
                im.save(OUT / f"{pname}_{label}.png")
                imgs[label] = im
                arrays[label] = arr
                pstats[label] = {
                    "sample_s": sample_s,
                    "calls": state["calls"],
                    "int8_calls": state["int8_calls"],
                    "fp16_calls": state["fp16_calls"],
                    "n_seen": sorted(state["n_seen"]),
                }
                del sampled, decoded
            ref_arr = arrays["stock_sdpa"]
            for label, _, _ in MODES:
                st = img_stats(arrays[label], ref_arr)
                pstats[label].update(st)
                print(
                    f"  {label:<11} sample={pstats[label]['sample_s']:5.2f}s | "
                    f"i8={pstats[label]['int8_calls']:3d} fp16={pstats[label]['fp16_calls']:3d} N={pstats[label]['n_seen']} | "
                    f"vs sdpa: MAE={st['mae_u8']:5.2f} PSNR={st['psnr_db']:5.2f} dB SSIM={st['ssim_global']:.4f}",
                    flush=True,
                )
            make_sheet(pname, imgs, pstats)
            if pname == "fishnet":
                make_crop_sheet(pname, imgs, {
                    "eyes_skin": (365, 110, 545, 290),
                    "floral_lace": (340, 445, 520, 625),
                    "fishnet_mesh": (110, 860, 290, 1040),
                })
            report["prompts"][pname] = pstats

        kmodel.Attention.forward = old_attn_forward
        (OUT / "attention-ab.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        mm.unload_all_models()
        print("\nDONE ->", OUT / "attention-ab.json", flush=True)


if __name__ == "__main__":
    main()
