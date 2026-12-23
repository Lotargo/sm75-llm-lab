"""Render paired A/B images on Moody v4 INT8-from-BF16 using saved Qwen3-VL conditionings."""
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

LABELS = ("bf16", "int8_bf16", "fp8", "int8_fp8", "w4a4_bf16")
PROMPTS = ("six_blocks", "seven_blocks")
WIDTH, HEIGHT = 896, 1152
SEED, STEPS, CFG = 27001, 8, 1.0


def img_metrics(cand_np: np.ndarray, ref_np: np.ndarray) -> dict:
    c = cand_np.astype(np.float32)
    r = ref_np.astype(np.float32)
    diff = c - r
    mae = float(np.abs(diff).mean())
    mse = float(np.square(diff).mean())
    rmse = math.sqrt(mse)
    psnr = float("inf") if mse == 0 else 20.0 * math.log10(255.0 / rmse)
    return {"mae_u8": mae, "rmse_u8": rmse, "psnr_db": psnr}


def make_sheet(prompt: str, imgs: dict[str, Image.Image], stats: dict[str, dict]) -> None:
    tw, th = 448, 576
    pad = 10
    header_h = 44
    cols = len(LABELS)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, th + header_h + 2 * pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for idx, label in enumerate(LABELS):
        x = pad + idx * (tw + pad)
        im = imgs[label].resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(im, (x, header_h + pad))
        if label == "bf16":
            text = f"{label} (ref)"
        else:
            s = stats[label]
            text = f"{label} | PSNR {s['psnr_db']:.1f} dB | MAE {s['mae_u8']:.1f}"
        draw.text((x + 6, 14), text, fill=(235, 235, 240))
    sheet.save(OUT / f"sheet_{prompt}.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    conds = {label: torch.load(HERE / f"conditioning-{label}.pt", map_location="cpu", weights_only=True) for label in LABELS}

    with torch.inference_mode():
        t0 = time.perf_counter()
        model = comfy.sd.load_diffusion_model(str(DIFFUSION_MODEL))
        sd = comfy.utils.load_torch_file(str(VAE_PATH))
        vae = comfy.sd.VAE(sd=sd)
        print(f"loaded Moody v4 INT8 + VAE in {time.perf_counter() - t0:.2f}s", flush=True)

        latent_template = nodes.EmptyLatentImage().generate(WIDTH, HEIGHT, 1)[0]
        ksampler = nodes.KSampler()
        vae_decoder = nodes.VAEDecode()
        report: dict = {"model": DIFFUSION_MODEL.name, "seed": SEED, "steps": STEPS, "cfg": CFG, "size": [WIDTH, HEIGHT], "prompts": {}}

        for prompt in PROMPTS:
            print(f"\n=== {prompt} ===", flush=True)
            latents: dict[str, torch.Tensor] = {}
            arrays: dict[str, np.ndarray] = {}
            pil_imgs: dict[str, Image.Image] = {}
            pstats: dict[str, dict] = {}
            for label in LABELS:
                c = conds[label][prompt]
                pos = [[c, {}]]
                neg = [[torch.zeros_like(c), {}]]
                torch.cuda.synchronize()
                t = time.perf_counter()
                sampled = ksampler.sample(model, SEED, STEPS, CFG, "euler", "simple", pos, neg, latent_template, denoise=1.0)[0]
                out_lat = sampled["samples"]
                torch.cuda.synchronize()
                sample_s = time.perf_counter() - t
                decoded = vae_decoder.decode(vae, sampled)[0]
                if decoded.shape[1] < 16 or decoded.shape[2] < 16:
                    raise RuntimeError(f"Unexpected decoded image shape {tuple(decoded.shape)} from latent {tuple(out_lat.shape)}")
                if label == LABELS[0]:
                    print(f"    shapes: lat={tuple(out_lat.shape)} img={tuple(decoded.shape)}", flush=True)
                arr = (decoded[0].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                im = Image.fromarray(arr)
                im.save(OUT / f"{prompt}_{label}.png")
                latents[label] = out_lat.detach().cpu().float()
                arrays[label] = arr
                pil_imgs[label] = im
                pstats[label] = {"sample_s": sample_s}
                print(f"  {label:<10} rendered in {sample_s:.2f}s", flush=True)
                del sampled, out_lat, decoded

            ref_arr = arrays["bf16"]
            ref_lat = latents["bf16"]
            ref_lat_norm = float(torch.linalg.vector_norm(ref_lat).item())
            for label in LABELS:
                if label == "bf16":
                    pstats[label].update({"mae_u8": 0.0, "rmse_u8": 0.0, "psnr_db": None, "latent_rel_l2": 0.0, "latent_cos": 1.0})
                    continue
                im_m = img_metrics(arrays[label], ref_arr)
                l_diff = latents[label] - ref_lat
                l_rel = float(torch.linalg.vector_norm(l_diff).item()) / ref_lat_norm
                l_cos = float(torch.nn.functional.cosine_similarity(latents[label].reshape(1, -1), ref_lat.reshape(1, -1)).item())
                pstats[label].update({**im_m, "latent_rel_l2": l_rel, "latent_cos": l_cos})
                print(
                    f"  vs bf16  {label:<10}: PSNR={im_m['psnr_db']:5.2f} dB  MAE={im_m['mae_u8']:5.2f}  "
                    f"lat_L2={l_rel*100:5.2f}%  lat_cos={l_cos:.5f}",
                    flush=True,
                )
            make_sheet(prompt, pil_imgs, pstats)
            report["prompts"][prompt] = pstats

        (OUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        mm.unload_all_models()
        print("\nDONE ->", OUT / "metrics.json", flush=True)


if __name__ == "__main__":
    main()
