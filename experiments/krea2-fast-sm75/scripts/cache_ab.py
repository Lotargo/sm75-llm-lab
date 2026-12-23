"""Benchmark Step Caching (full-step skip + FirstBlockCache) vs fewer steps on Moody v4 W4A4 + ck_i8_s2."""
from __future__ import annotations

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
import comfy.ldm.krea2.model as kmodel
import comfy.model_management as mm
import comfy.sd
import comfy.utils
import nodes

import edge_ops
import grouped

HERE = Path(__file__).parent
OUT = HERE / "cache_renders"
MODELS = Path(os.environ["LOCALAPPDATA"]) / "Comfy-Desktop/ComfyUI-Shared/models"
DIFFUSION_MODEL = MODELS / "diffusion_models/moodyKrea2Mix_v40-W4A4-ConvRot-from-BF16.safetensors"
TEXT_ENCODER = MODELS / "text_encoders/qwen3vl_4b-INT8-ConvRot-from-BF16.safetensors"
VAE_PATH = MODELS / "vae/madebyollin_texture_fix_bf16.safetensors"

WIDTH, HEIGHT = 896, 1152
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

# (label, steps, attn_mode, cache_mode, skip_steps, fbc_thresh)
MODES = [
    ("sm75_8s", 8, "sm75", "none", (), None),
    ("ck_s2_8s", 8, "ck_s2", "none", (), None),
    ("ck_s2_7s", 7, "ck_s2", "none", (), None),
    ("ck_s2_6s", 6, "ck_s2", "none", (), None),
    ("skip5", 8, "ck_s2", "full_skip", (5,), None),
    ("skip46", 8, "ck_s2", "full_skip", (4, 6), None),
    ("fbc_06", 8, "ck_s2", "fbc", (), 0.06),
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
    ssim_global = ((2 * mc * mr + c1) * (2 * cov + c2)) / ((mc**2 + mr**2 + c1) * (vc + vr + c2))
    return {"mae_u8": mae, "psnr_db": psnr, "ssim_global": ssim_global}


def make_sheet(name: str, imgs: dict[str, Image.Image], stats: dict[str, dict]) -> None:
    tw, th = 310, 398
    pad, hh = 8, 46
    cols = len(MODES)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, th + hh + 2 * pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (label, *_) in enumerate(MODES):
        x = pad + i * (tw + pad)
        sheet.paste(imgs[label].resize((tw, th), Image.Resampling.LANCZOS), (x, hh + pad))
        s = stats[label]
        ps = "REF" if s["mae_u8"] == 0 else f"{s['psnr_db']:.1f}dB MAE {s['mae_u8']:.1f}"
        draw.text((x + 4, 14), f"{label} | {s['sample_s']:.2f}s | {ps}", fill=(235, 235, 240))
    sheet.save(OUT / f"sheet_cache_{name}.png")


def make_crop_sheet(name: str, imgs: dict[str, Image.Image], boxes: dict[str, tuple[int, int, int, int]]) -> None:
    cw, ch = 256, 256
    pad, hh = 8, 30
    cols = len(MODES)
    rows = len(boxes)
    sheet = Image.new("RGB", (cols * cw + (cols + 1) * pad, rows * (ch + hh) + (rows + 1) * pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for r_idx, (cname, box) in enumerate(boxes.items()):
        y = pad + r_idx * (ch + hh + pad)
        for c_idx, (label, *_) in enumerate(MODES):
            x = pad + c_idx * (cw + pad)
            crop = imgs[label].crop(box).resize((cw, ch), Image.Resampling.NEAREST)
            sheet.paste(crop, (x, y + hh))
            draw.text((x + 4, y + 8), f"{label} ({cname})", fill=(235, 235, 240))
    sheet.save(OUT / f"sheet_cache_crops_{name}.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    conds = {}
    with torch.inference_mode():
        clip = comfy.sd.load_clip([str(TEXT_ENCODER)], clip_type=comfy.sd.CLIPType.KREA2)
        for pname, ptxt in PROMPTS.items():
            conds[pname] = clip.encode_from_tokens(clip.tokenize(ptxt), return_dict=True)["cond"].detach().cpu()
        del clip
        mm.unload_all_models()
        torch.cuda.empty_cache()

        model = comfy.sd.load_diffusion_model(str(DIFFUSION_MODEL))
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(VAE_PATH)))
        latent_template = nodes.EmptyLatentImage().generate(WIDTH, HEIGHT, 1)[0]
        ksampler = nodes.KSampler()
        vae_decoder = nodes.VAEDecode()

        old_attn_fwd = kmodel.Attention.forward
        old_block_fwd = kmodel.SingleStreamBlock.forward
        dm = model.model.diffusion_model
        n_blocks = len(dm.blocks)
        assert n_blocks == 28, f"Expected 28 blocks, got {n_blocks}"

        st = {
            "attn_mode": "sm75",
            "cache_mode": "none",
            "skip_steps": (),
            "fbc_thresh": None,
            "step": 0,
            "skip_this_step": False,
            "prev_full_res": None,
            "prev_b0_res": None,
            "prev_tail_res": None,
            "x_in": None,
            "b0_out": None,
            "drifts": [],
            "skipped_steps": [],
            "full_steps": 0,
            "b0_only_steps": 0,
            "skipped_count": 0,
        }

        def reset_state(attn_mode, cache_mode, skip_steps, fbc_thresh):
            st.update({
                "attn_mode": attn_mode,
                "cache_mode": cache_mode,
                "skip_steps": tuple(skip_steps),
                "fbc_thresh": fbc_thresh,
                "step": 0,
                "skip_this_step": False,
                "prev_full_res": None,
                "prev_b0_res": None,
                "prev_tail_res": None,
                "x_in": None,
                "b0_out": None,
                "drifts": [],
                "skipped_steps": [],
                "full_steps": 0,
                "b0_only_steps": 0,
                "skipped_count": 0,
            })

        def project(x, norm, freqs):
            scale = mm.cast_to(norm.scale, device=x.device, dtype=torch.float32) + 1.0
            return edge_ops.norm_rope(x, scale, freqs, norm.eps, 1)

        def patched_attn(self, x, freqs=None, mask=None, transformer_options=None):
            opts = {} if transformer_options is None else transformer_options
            if x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != 6144 or x.shape[1] < 2048 or mask is not None:
                return old_attn_fwd(self, x, freqs, mask, opts)
            n = x.shape[1]
            use_ck = st["attn_mode"] == "ck_s2" and st["step"] >= 2
            q0, k0, v, g = self.wq(x), self.wk(x), self.wv(x), self.gate(x)
            v = v.view(1, n, 12, 128).transpose(1, 2)
            q = project(q0, self.qknorm.qnorm, freqs)
            k = project(k0, self.qknorm.knorm, freqs)
            del q0, k0
            if use_ck:
                out = ck.int8_attention(q, k, v.contiguous()).transpose(1, 2).reshape(1, n, 6144).contiguous()
            else:
                out = grouped.attention(q, k, v, None)
            del q, k, v
            return self.wo(edge_ops.apply_gate(out, g))

        def patched_block(self, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options=None):
            opts = {} if transformer_options is None else transformer_options
            bi = opts.get("block_index", -1)
            cm = st["cache_mode"]
            if cm == "none" or bi < 0:
                if bi == n_blocks - 1:
                    st["step"] += 1
                    st["full_steps"] += 1
                return old_block_fwd(self, x, vec, freqs, mask, timestep_zero_index, opts)

            if cm == "full_skip":
                if bi == 0:
                    st["skip_this_step"] = st["step"] in st["skip_steps"] and st["prev_full_res"] is not None
                    st["x_in"] = x
                    if st["skip_this_step"]:
                        st["skipped_steps"].append(st["step"])
                        st["skipped_count"] += 1
                        return x
                if st["skip_this_step"]:
                    if bi == n_blocks - 1:
                        out = st["x_in"] + st["prev_full_res"]
                        st["x_in"] = None
                        st["step"] += 1
                        return out
                    return x
                out = old_block_fwd(self, x, vec, freqs, mask, timestep_zero_index, opts)
                if bi == n_blocks - 1:
                    st["prev_full_res"] = (out - st["x_in"]).detach()
                    st["x_in"] = None
                    st["step"] += 1
                    st["full_steps"] += 1
                return out

            # FirstBlockCache (fbc)
            if bi == 0:
                out0 = old_block_fwd(self, x, vec, freqs, mask, timestep_zero_index, opts)
                b0_res = out0 - x
                drift = None
                if st["prev_b0_res"] is not None:
                    denom = float(st["prev_b0_res"].abs().mean().item())
                    drift = float((b0_res - st["prev_b0_res"]).abs().mean().item()) / max(denom, 1e-6)
                st["drifts"].append(None if drift is None else round(drift, 4))
                # Always compute step 0 and step 1 (composition lock) in full
                if st["step"] >= 2 and drift is not None and st["prev_tail_res"] is not None and drift < st["fbc_thresh"]:
                    st["skip_this_step"] = True
                    st["skipped_steps"].append(st["step"])
                    st["b0_only_steps"] += 1
                else:
                    st["skip_this_step"] = False
                    st["prev_b0_res"] = b0_res.detach()
                    st["b0_out"] = out0
                return out0

            if st["skip_this_step"]:
                if bi == n_blocks - 1:
                    out = x + st["prev_tail_res"]
                    st["step"] += 1
                    return out
                return x

            out = old_block_fwd(self, x, vec, freqs, mask, timestep_zero_index, opts)
            if bi == n_blocks - 1:
                st["prev_tail_res"] = (out - st["b0_out"]).detach()
                st["b0_out"] = None
                st["step"] += 1
                st["full_steps"] += 1
            return out

        kmodel.Attention.forward = patched_attn
        kmodel.SingleStreamBlock.forward = patched_block

        # Warmup both attention paths
        print("Warming up...", flush=True)
        for am in ("sm75", "ck_s2"):
            reset_state(am, "none", (), None)
            c = conds["fishnet"]
            _ = ksampler.sample(model, SEED, 3, CFG, "euler", "simple", [[c, {}]], [[torch.zeros_like(c), {}]], latent_template, denoise=1.0)
            torch.cuda.synchronize()

        report = {"model": DIFFUSION_MODEL.name, "size": [WIDTH, HEIGHT], "seed": SEED, "prompts": {}}
        for pname in PROMPTS:
            print(f"\n=== {pname} ===", flush=True)
            c = conds[pname]
            pos, neg = [[c, {}]], [[torch.zeros_like(c), {}]]
            imgs, arrays, pstats = {}, {}, {}
            for label, steps, am, cm, skips, thr in MODES:
                reset_state(am, cm, skips, thr)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                sampled = ksampler.sample(model, SEED, steps, CFG, "euler", "simple", pos, neg, latent_template, denoise=1.0)[0]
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
                    "steps": steps,
                    "full_steps": st["full_steps"],
                    "b0_only_steps": st["b0_only_steps"],
                    "skipped_steps": list(st["skipped_steps"]),
                    "drifts": list(st["drifts"]),
                }
                del sampled, decoded
            ref_arr = arrays["sm75_8s"]
            for label, *_ in MODES:
                s = img_stats(arrays[label], ref_arr)
                pstats[label].update(s)
                d_str = f" drifts={pstats[label]['drifts']}" if pstats[label]["drifts"] else ""
                print(
                    f"  {label:<10} {pstats[label]['sample_s']:5.2f}s | "
                    f"full={pstats[label]['full_steps']} skip={pstats[label]['skipped_steps']} | "
                    f"PSNR={s['psnr_db']:5.2f} dB MAE={s['mae_u8']:5.2f} SSIM={s['ssim_global']:.4f}{d_str}",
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

        kmodel.Attention.forward = old_attn_fwd
        kmodel.SingleStreamBlock.forward = old_block_fwd
        (OUT / "cache-ab.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        mm.unload_all_models()
        print("\nDONE ->", OUT / "cache-ab.json", flush=True)


if __name__ == "__main__":
    main()
