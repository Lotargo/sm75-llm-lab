"""Compare 6 Qwen-Image/Krea2-compatible VAEs on one matched Moody v4 latent (fishnets, lace, skin, shadows)."""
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
OUT = HERE / "vae_renders"
MODELS = Path(os.environ["LOCALAPPDATA"]) / "Comfy-Desktop/ComfyUI-Shared/models"
TEST_VAE = Path(__file__).resolve().parents[2] / "models/vae-test"

DIFFUSION_MODEL = MODELS / "diffusion_models/moodyKrea2Mix_v40-INT8-ConvRot-from-BF16.safetensors"
TEXT_ENCODER = MODELS / "text_encoders/qwen3vl_4b-INT8-ConvRot-from-BF16.safetensors"

VAES = [
    ("base_bf16", MODELS / "vae/qwen_image_vae.safetensors"),
    ("madebyollin_bf16", TEST_VAE / "madebyollin_texture_fix_bf16.safetensors"),
    ("silvermoong_x05", TEST_VAE / "silvermoong_sharp_x0.5_bf16.safetensors"),
    ("silvermoong_x10", TEST_VAE / "silvermoong_sharp_x1.0_bf16.safetensors"),
    ("merserk_fp32", TEST_VAE / "merserk_sharp_fp32.safetensors"),
    ("felldude_hdr_fp32", TEST_VAE / "felldude_hdr_fp32.safetensors"),
]

PROMPT = (
    "High-fashion editorial photograph, 85 mm lens, natural moody window light from camera-left with deep rich shadows on the right. "
    "One adult woman seated on a dark walnut stool in a dim studio, full three-quarter portrait from head to mid-calf. "
    "She has fair natural skin with fine visible pores, light freckles across her nose, detailed eyelashes, dark brown hair with loose fine strands catching the side light, and calm confident eyes looking into the camera. "
    "She wears a tailored black silk slip dress trimmed with delicate fine floral black lace along the neckline, sheer black fine-mesh fishnet stockings clearly showing every tiny diamond thread across her thighs and knees, and thin matte leather straps. "
    "Background is a softly out-of-focus dark plaster wall with smooth shadow falloff. Crisp photographic film grain, realistic fabric weaves, no airbrushing, sharp focus on her eyes, skin texture, lace edge, and fishnet mesh."
)

WIDTH, HEIGHT = 896, 1152
SEED, STEPS, CFG = 27001, 8, 1.0


def grad_energy(arr: np.ndarray) -> float:
    g = arr.astype(np.float32).mean(axis=-1)
    gx = g[:, 1:] - g[:, :-1]
    gy = g[1:, :] - g[:-1, :]
    return float(np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2).mean())


def diff_stats(cand: np.ndarray, ref: np.ndarray) -> dict:
    d = cand.astype(np.float32) - ref.astype(np.float32)
    mae = float(np.abs(d).mean())
    mse = float(np.square(d).mean())
    psnr = float("inf") if mse == 0 else 20.0 * math.log10(255.0 / math.sqrt(mse))
    return {"mae_u8": mae, "psnr_db": psnr}


def diffusers_to_comfy_qwen_vae(sd: dict[str, torch.Tensor], ref_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if "quant_conv.weight" not in sd:
        return sd
    out: dict[str, torch.Tensor] = {}

    def map_resnet(prefix: str, rest: str) -> str:
        for src, dst in (
            ("norm1.", "residual.0."),
            ("conv1.", "residual.2."),
            ("norm2.", "residual.3."),
            ("conv2.", "residual.6."),
            ("conv_shortcut.", "shortcut."),
        ):
            if rest.startswith(src):
                return f"{prefix}.{dst}{rest[len(src):]}"
        raise KeyError(f"Unmapped resnet key: {prefix} {rest}")

    for k, v in sd.items():
        if k.startswith("quant_conv."):
            nk = "conv1." + k[len("quant_conv."):]
        elif k.startswith("post_quant_conv."):
            nk = "conv2." + k[len("post_quant_conv."):]
        elif k.startswith(("encoder.conv_in.", "decoder.conv_in.")):
            side = k.split(".")[0]
            nk = f"{side}.conv1." + k.split(".", 2)[2]
        elif k.startswith(("encoder.conv_out.", "decoder.conv_out.")):
            side = k.split(".")[0]
            nk = f"{side}.head.2." + k.split(".", 2)[2]
        elif k.startswith(("encoder.norm_out.", "decoder.norm_out.")):
            side = k.split(".")[0]
            nk = f"{side}.head.0." + k.split(".", 2)[2]
        elif ".mid_block." in k:
            side, rest = k.split(".mid_block.", 1)
            if rest.startswith("resnets.0."):
                nk = map_resnet(f"{side}.middle.0", rest[len("resnets.0."):])
            elif rest.startswith("resnets.1."):
                nk = map_resnet(f"{side}.middle.2", rest[len("resnets.1."):])
            elif rest.startswith("attentions.0."):
                nk = f"{side}.middle.1." + rest[len("attentions.0."):]
            else:
                raise KeyError(k)
        elif k.startswith("decoder.up_blocks."):
            parts = k.split(".")
            b = int(parts[2])
            if parts[3] == "resnets":
                r = int(parts[4])
                nk = map_resnet(f"decoder.upsamples.{b * 4 + r}", ".".join(parts[5:]))
            elif parts[3] == "upsamplers":
                nk = f"decoder.upsamples.{b * 4 + 3}." + ".".join(parts[5:])
            else:
                raise KeyError(k)
        elif k.startswith("encoder.down_blocks."):
            parts = k.split(".")
            idx = int(parts[2])
            rest = ".".join(parts[3:])
            if rest.startswith(("resample.", "time_conv.")):
                nk = f"encoder.downsamples.{idx}.{rest}"
            else:
                nk = map_resnet(f"encoder.downsamples.{idx}", rest)
        else:
            raise KeyError(f"Unmapped key: {k}")
        assert nk in ref_sd and tuple(v.shape) == tuple(ref_sd[nk].shape), (k, nk, tuple(v.shape), tuple(ref_sd.get(nk, torch.empty(0)).shape))
        out[nk] = v
    assert set(out) == set(ref_sd), (set(out) - set(ref_sd), set(ref_sd) - set(out))
    return out


def weight_check(base_sd: dict, cand_sd: dict) -> dict:
    enc_err, enc_ref = 0.0, 0.0
    dec_err, dec_ref = 0.0, 0.0
    for k, vb in base_sd.items():
        if k not in cand_sd:
            continue
        a = vb.float()
        b = cand_sd[k].float()
        dn = float((a - b).square().sum().item())
        rn = float(a.square().sum().item())
        if k.startswith("encoder."):
            enc_err += dn
            enc_ref += rn
        elif k.startswith("decoder."):
            dec_err += dn
            dec_ref += rn
    dtypes = sorted({str(v.dtype) for v in cand_sd.values()})
    return {
        "dtypes": dtypes,
        "encoder_rel_l2": math.sqrt(enc_err / enc_ref) if enc_ref else 0.0,
        "decoder_rel_l2": math.sqrt(dec_err / dec_ref) if dec_ref else 0.0,
    }


def make_full_sheet(imgs: dict[str, Image.Image], stats: dict[str, dict]) -> None:
    tw, th = 336, 432
    pad, hh = 8, 42
    cols = len(VAES)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, th + hh + 2 * pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (label, _) in enumerate(VAES):
        x = pad + i * (tw + pad)
        sheet.paste(imgs[label].resize((tw, th), Image.Resampling.LANCZOS), (x, hh + pad))
        s = stats[label]
        draw.text((x + 4, 12), f"{label} | grad {s['grad_energy']:.2f}", fill=(235, 235, 240))
    sheet.save(OUT / "sheet_vae_full.png")


def make_crop_sheet(imgs: dict[str, Image.Image], boxes: dict[str, tuple[int, int, int, int]]) -> None:
    # 3 rows (crops) x 6 cols (VAEs), nearest-neighbor upscale to show real pixels
    cw, ch = 320, 320
    pad, hh = 8, 34
    cols = len(VAES)
    rows = len(boxes)
    sheet = Image.new("RGB", (cols * cw + (cols + 1) * pad, rows * (ch + hh) + (rows + 1) * pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for r_idx, (cname, box) in enumerate(boxes.items()):
        y = pad + r_idx * (ch + hh + pad)
        for c_idx, (label, _) in enumerate(VAES):
            x = pad + c_idx * (cw + pad)
            crop = imgs[label].crop(box).resize((cw, ch), Image.Resampling.NEAREST)
            sheet.paste(crop, (x, y + hh))
            draw.text((x + 4, y + 10), f"{label} ({cname})", fill=(235, 235, 240))
    sheet.save(OUT / "sheet_vae_crops.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lat_path = OUT / "test_fishnet_latent.pt"

    with torch.inference_mode():
        if lat_path.exists():
            print("Reusing saved latent:", lat_path, flush=True)
            sampled = {"samples": torch.load(lat_path, map_location="cpu", weights_only=True)}
        else:
            t0 = time.perf_counter()
            clip = comfy.sd.load_clip([str(TEXT_ENCODER)], clip_type=comfy.sd.CLIPType.KREA2)
            tokens = clip.tokenize(PROMPT)
            cond = clip.encode_from_tokens(tokens, return_dict=True)["cond"].detach().cpu()
            del clip
            mm.unload_all_models()
            torch.cuda.empty_cache()
            print(f"Encoded prompt in {time.perf_counter() - t0:.2f}s", flush=True)

            model = comfy.sd.load_diffusion_model(str(DIFFUSION_MODEL))
            latent_template = nodes.EmptyLatentImage().generate(WIDTH, HEIGHT, 1)[0]
            pos = [[cond, {}]]
            neg = [[torch.zeros_like(cond), {}]]
            sampled = nodes.KSampler().sample(model, SEED, STEPS, CFG, "euler", "simple", pos, neg, latent_template, denoise=1.0)[0]
            torch.save(sampled["samples"].detach().cpu(), lat_path)
            del model
            mm.unload_all_models()
            torch.cuda.empty_cache()
            print("Saved latent ->", lat_path, flush=True)

        vae_decoder = nodes.VAEDecode()
        base_sd = comfy.utils.load_torch_file(str(VAES[0][1]))
        imgs: dict[str, Image.Image] = {}
        arrays: dict[str, np.ndarray] = {}
        stats: dict[str, dict] = {}
        ref_arr = None

        for label, path in VAES:
            sd = base_sd if label == "base_bf16" else diffusers_to_comfy_qwen_vae(comfy.utils.load_torch_file(str(path)), base_sd)
            w_info = weight_check(base_sd, sd)
            vae = comfy.sd.VAE(sd=sd)
            # Warm once then time decode
            _ = vae_decoder.decode(vae, sampled)[0]
            torch.cuda.synchronize()
            t = time.perf_counter()
            decoded = vae_decoder.decode(vae, sampled)[0]
            torch.cuda.synchronize()
            dec_s = time.perf_counter() - t
            arr = (decoded[0].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            im = Image.fromarray(arr)
            im.save(OUT / f"{label}.png")
            imgs[label] = im
            arrays[label] = arr
            if ref_arr is None:
                ref_arr = arr
                d_info = {"mae_u8": 0.0, "psnr_db": None}
            else:
                d_info = diff_stats(arr, ref_arr)
            ge = grad_energy(arr)
            stats[label] = {"decode_s": dec_s, "grad_energy": ge, **d_info, **w_info}
            print(
                f"  {label:<18} {dec_s:.3f}s | grad={ge:5.2f} | "
                f"enc_L2={w_info['encoder_rel_l2']*100:5.2f}% dec_L2={w_info['decoder_rel_l2']*100:5.2f}% | "
                f"vs_base MAE={d_info['mae_u8']:5.2f} dtypes={w_info['dtypes']}",
                flush=True,
            )
            del vae, decoded
            if label != "base_bf16":
                del sd
            mm.unload_all_models()
            torch.cuda.empty_cache()

        make_full_sheet(imgs, stats)
        # Default 3 regions for 896x1152 portrait (can be refined after visually inspecting full frame)
        boxes = {
            "eyes_skin": (365, 110, 545, 290),
            "floral_lace": (340, 445, 520, 625),
            "fishnet_mesh": (110, 860, 290, 1040),
            "lace_shadow": (340, 855, 520, 1035),
        }
        make_crop_sheet(imgs, boxes)
        (OUT / "vae-metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
        print("DONE ->", OUT, flush=True)


if __name__ == "__main__":
    main()
