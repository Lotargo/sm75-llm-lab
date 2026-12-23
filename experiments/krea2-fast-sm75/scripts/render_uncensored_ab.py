"""Compare Felldude FP32 and its INT8-ConvRot (embed/norms F32) against orig BF16 & int8_bf16."""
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

import numpy as np
from PIL import Image, ImageDraw
import torch
import comfy.model_management as mm
import comfy.sd
import comfy.utils
import nodes

HERE = Path(__file__).parent
OUT = HERE / "renders"
MODELS = Path(os.environ["LOCALAPPDATA"]) / "Comfy-Desktop/ComfyUI-Shared/models"
DIFFUSION_MODEL = MODELS / "diffusion_models/moodyKrea2Mix_v40-INT8-ConvRot-from-BF16.safetensors"
VAE_PATH = MODELS / "vae/qwen_image_vae.safetensors"

NEW_LABELS = ("uncensored_fp32", "uncensored_int8_f32")
SHEET_LABELS = ("bf16", "int8_bf16", "uncensored_fp32", "uncensored_int8_f32", "fp8")
PROMPTS = ("six_blocks", "seven_blocks")
WIDTH, HEIGHT = 896, 1152
SEED, STEPS, CFG = 27001, 8, 1.0


def cond_metrics(cand: torch.Tensor, ref: torch.Tensor) -> dict:
    c, r = cand.float(), ref.float()
    diff = c - r
    rel_l2 = float(torch.linalg.vector_norm(diff).item() / torch.linalg.vector_norm(r).item())
    cos_v = torch.nn.functional.cosine_similarity(c.reshape(-1, c.shape[-1]), r.reshape(-1, r.shape[-1]), dim=-1)
    c_t, r_t = c.reshape(-1, 12, 2560), r.reshape(-1, 12, 2560)
    taps = [float(torch.linalg.vector_norm(c_t[:, i] - r_t[:, i]).item() / torch.linalg.vector_norm(r_t[:, i]).item()) for i in range(12)]
    return {
        "rel_l2": rel_l2,
        "mean_cos": float(cos_v.mean().item()),
        "min_cos": float(cos_v.min().item()),
        "max_abs": float(diff.abs().max().item()),
        "worst_tap_idx": int(max(range(12), key=lambda i: taps[i])),
        "worst_tap_rel_l2": max(taps),
        "tap_rel_l2": taps,
    }


def img_metrics(cand_np: np.ndarray, ref_np: np.ndarray) -> dict:
    diff = cand_np.astype(np.float32) - ref_np.astype(np.float32)
    mae = float(np.abs(diff).mean())
    mse = float(np.square(diff).mean())
    psnr = float("inf") if mse == 0 else 20.0 * math.log10(255.0 / math.sqrt(mse))
    return {"mae_u8": mae, "psnr_db": psnr}


def make_sheet(prompt: str, imgs: dict[str, Image.Image], stats: dict[str, dict]) -> None:
    tw, th = 448, 576
    pad = 10
    header_h = 44
    cols = len(SHEET_LABELS)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, th + header_h + 2 * pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for idx, label in enumerate(SHEET_LABELS):
        x = pad + idx * (tw + pad)
        sheet.paste(imgs[label].resize((tw, th), Image.Resampling.LANCZOS), (x, header_h + pad))
        if label == "bf16":
            text = "bf16 (ref)"
        else:
            s = stats[label]
            text = f"{label} | {s['psnr_db']:.1f} dB | MAE {s['mae_u8']:.1f}"
        draw.text((x + 6, 14), text, fill=(235, 235, 240))
    sheet.save(OUT / f"sheet_uncensored_{prompt}.png")


def main() -> None:
    conds = {lbl: torch.load(HERE / f"conditioning-{lbl}.pt", map_location="cpu", weights_only=True) for lbl in ("bf16", "int8_bf16", "fp8", *NEW_LABELS)}
    cond_report = {}
    for p in ("short", "six_blocks", "seven_blocks"):
        print(f"\n=== Conditioning: {p} ===", flush=True)
        m_u_vs_bf = cond_metrics(conds["uncensored_fp32"][p], conds["bf16"][p])
        m_ui_vs_u = cond_metrics(conds["uncensored_int8_f32"][p], conds["uncensored_fp32"][p])
        m_ui_vs_bf = cond_metrics(conds["uncensored_int8_f32"][p], conds["bf16"][p])
        m_ib_vs_bf = cond_metrics(conds["int8_bf16"][p], conds["bf16"][p])
        print(f"  orig int8_bf16 vs orig_bf16      : L2={m_ib_vs_bf['rel_l2']*100:5.2f}%  min_cos={m_ib_vs_bf['min_cos']:.5f}  max={m_ib_vs_bf['max_abs']:6.2f}", flush=True)
        print(f"  unc_fp32       vs orig_bf16      : L2={m_u_vs_bf['rel_l2']*100:5.2f}%  min_cos={m_u_vs_bf['min_cos']:.5f}  max={m_u_vs_bf['max_abs']:6.2f}  (finetune shift)", flush=True)
        print(f"  unc_int8_f32   vs unc_fp32       : L2={m_ui_vs_u['rel_l2']*100:5.2f}%  min_cos={m_ui_vs_u['min_cos']:.5f}  max={m_ui_vs_u['max_abs']:6.2f}  (pure quant err)", flush=True)
        print(f"  unc_int8_f32   vs orig_bf16      : L2={m_ui_vs_bf['rel_l2']*100:5.2f}%  min_cos={m_ui_vs_bf['min_cos']:.5f}  max={m_ui_vs_bf['max_abs']:6.2f}  (total delta)", flush=True)
        cond_report[p] = {
            "int8_bf16_vs_orig_bf16": m_ib_vs_bf,
            "unc_fp32_vs_orig_bf16": m_u_vs_bf,
            "unc_int8_f32_vs_unc_fp32": m_ui_vs_u,
            "unc_int8_f32_vs_orig_bf16": m_ui_vs_bf,
        }
    (HERE / "uncensored-conditioning.json").write_text(json.dumps(cond_report, indent=2), encoding="utf8")

    # Render only the 2 new encoders and combine with already saved renders
    prev = json.loads((OUT / "metrics.json").read_text(encoding="utf8"))
    with torch.inference_mode():
        model = comfy.sd.load_diffusion_model(str(DIFFUSION_MODEL))
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(VAE_PATH)))
        latent_template = nodes.EmptyLatentImage().generate(WIDTH, HEIGHT, 1)[0]
        ksampler = nodes.KSampler()
        vae_decoder = nodes.VAEDecode()
        render_report = {}
        for prompt in PROMPTS:
            print(f"\n=== Render: {prompt} ===", flush=True)
            imgs = {lbl: Image.open(OUT / f"{prompt}_{lbl}.png").convert("RGB") for lbl in ("bf16", "int8_bf16", "fp8")}
            ref_np = np.array(imgs["bf16"])
            stats = {lbl: prev["prompts"][prompt][lbl] for lbl in ("bf16", "int8_bf16", "fp8")}
            for label in NEW_LABELS:
                c = conds[label][prompt]
                pos = [[c, {}]]
                neg = [[torch.zeros_like(c), {}]]
                torch.cuda.synchronize()
                t = time.perf_counter()
                sampled = ksampler.sample(model, SEED, STEPS, CFG, "euler", "simple", pos, neg, latent_template, denoise=1.0)[0]
                torch.cuda.synchronize()
                sample_s = time.perf_counter() - t
                decoded = vae_decoder.decode(vae, sampled)[0]
                arr = (decoded[0].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                im = Image.fromarray(arr)
                im.save(OUT / f"{prompt}_{label}.png")
                imgs[label] = im
                stats[label] = {"sample_s": sample_s, **img_metrics(arr, ref_np)}
                print(f"  {label:<20} {sample_s:.2f}s | vs orig_bf16: PSNR={stats[label]['psnr_db']:.2f} dB  MAE={stats[label]['mae_u8']:.2f}", flush=True)
                del sampled, decoded
            # Also report pure quantization pixel error: unc_int8_f32 vs unc_fp32
            q_m = img_metrics(np.array(imgs["uncensored_int8_f32"]), np.array(imgs["uncensored_fp32"]))
            print(f"  pure quant err (unc_int8_f32 vs unc_fp32): PSNR={q_m['psnr_db']:.2f} dB  MAE={q_m['mae_u8']:.2f}", flush=True)
            stats["unc_int8_f32_vs_unc_fp32"] = q_m
            make_sheet(prompt, imgs, stats)
            render_report[prompt] = stats
        (OUT / "uncensored-metrics.json").write_text(json.dumps(render_report, indent=2), encoding="utf8")
        mm.unload_all_models()
        print("\nDONE ->", OUT / "uncensored-metrics.json", flush=True)


if __name__ == "__main__":
    main()
