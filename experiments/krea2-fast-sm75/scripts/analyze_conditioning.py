"""Compare saved Krea2 Qwen3-VL conditioning tensors against the full BF16 baseline."""
from __future__ import annotations

import json
import math
from pathlib import Path
import torch

HERE = Path(__file__).parent
LABELS = ("bf16", "fp8", "int8_fp8", "int8_bf16", "w4a4_bf16")


def metrics(cand: torch.Tensor, ref: torch.Tensor) -> dict:
    c = cand.float()
    r = ref.float()
    diff = c - r
    ref_norm = float(torch.linalg.vector_norm(r).item())
    diff_norm = float(torch.linalg.vector_norm(diff).item())
    rel_l2 = diff_norm / ref_norm if ref_norm else float("nan")
    cos = float(torch.nn.functional.cosine_similarity(c.reshape(-1, c.shape[-1]), r.reshape(-1, r.shape[-1]), dim=-1).mean().item())
    min_cos = float(torch.nn.functional.cosine_similarity(c.reshape(-1, c.shape[-1]), r.reshape(-1, r.shape[-1]), dim=-1).min().item())
    max_abs = float(diff.abs().max().item())
    # Per-tap (12 x 2560) breakdown
    c_taps = c.reshape(-1, 12, 2560)
    r_taps = r.reshape(-1, 12, 2560)
    tap_rel_l2 = []
    for t in range(12):
        rn = float(torch.linalg.vector_norm(r_taps[:, t]).item())
        dn = float(torch.linalg.vector_norm(c_taps[:, t] - r_taps[:, t]).item())
        tap_rel_l2.append(dn / rn if rn else float("nan"))
    return {
        "rel_l2": rel_l2,
        "mean_token_cos": cos,
        "min_token_cos": min_cos,
        "max_abs": max_abs,
        "tap_rel_l2": tap_rel_l2,
        "worst_tap_idx": int(max(range(12), key=lambda i: tap_rel_l2[i])),
        "worst_tap_rel_l2": max(tap_rel_l2),
    }


def main() -> None:
    loaded = {}
    meta = {}
    for label in LABELS:
        pt = HERE / f"conditioning-{label}.pt"
        js = HERE / f"conditioning-{label}.json"
        if pt.exists() and js.exists():
            loaded[label] = torch.load(pt, map_location="cpu", weights_only=True)
            meta[label] = json.loads(js.read_text(encoding="utf8"))
        else:
            print(f"SKIP missing {label}")
    assert "bf16" in loaded, "Missing bf16 baseline"
    ref_all = loaded["bf16"]
    prompts = list(ref_all.keys())

    # Verify identical tokenization across all variants
    for p in prompts:
        ref_hash = meta["bf16"]["prompts"][p]["token_hash"]
        ref_len = meta["bf16"]["prompts"][p]["tokens"]
        for label, m in meta.items():
            assert m["prompts"][p]["token_hash"] == ref_hash, f"token_hash mismatch: {label} {p}"
            assert m["prompts"][p]["tokens"] == ref_len, f"token count mismatch: {label} {p}"

    report: dict = {"prompts": {}, "timing": {}}
    for p in prompts:
        ref = ref_all[p]
        report["prompts"][p] = {
            "tokens": meta["bf16"]["prompts"][p]["tokens"],
            "shape": list(ref.shape),
            "variants": {},
        }
        report["timing"][p] = {}
        for label in LABELS:
            if label not in loaded:
                continue
            info = meta[label]["prompts"][p]
            secs = sorted(info["seconds"])
            med_s = secs[len(secs) // 2]
            report["timing"][p][label] = {
                "median_s": med_s,
                "seconds": info["seconds"],
                "torch_peak_mib": max(info["torch_peak_mib"]),
                "load_s": meta[label]["load_seconds"],
            }
            if label == "bf16":
                continue
            report["prompts"][p]["variants"][label] = metrics(loaded[label][p], ref)

    out = HERE / "conditioning-comparison.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf8")

    # Compact console summary
    for p in prompts:
        print(f"\n=== {p} ({report['prompts'][p]['tokens']} tokens, shape {report['prompts'][p]['shape']}) ===")
        t = report["timing"][p]["bf16"]
        print(f"  bf16       : rel_l2=0.0000%  cos=1.000000  max=0.0000  med={t['median_s']:.3f}s  peak={t['torch_peak_mib']:.0f} MiB  load={t['load_s']:.2f}s")
        for label in LABELS[1:]:
            if label not in report["prompts"][p]["variants"]:
                continue
            v = report["prompts"][p]["variants"][label]
            t = report["timing"][p][label]
            print(
                f"  {label:<10} : rel_l2={v['rel_l2']*100:.4f}%  cos={v['mean_token_cos']:.6f} (min {v['min_token_cos']:.5f})  "
                f"worst_tap[{v['worst_tap_idx']}]={v['worst_tap_rel_l2']*100:.3f}%  max={v['max_abs']:.4f}  "
                f"med={t['median_s']:.3f}s  peak={t['torch_peak_mib']:.0f} MiB  load={t['load_s']:.2f}s"
            )


if __name__ == "__main__":
    main()
