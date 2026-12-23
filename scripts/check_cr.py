"""Independent checks for the local bridge on the real device and checkpoint."""

import json

import torch
from convert_cr import BASE, DST, KEYS, SRC, hadamard
from qwen_cr import Device, Qwen, encode, tokenizer
from safetensors import safe_open


@torch.inference_mode()
def validate():
    torch.set_num_threads(4)
    torch.manual_seed(127)
    d = Device()
    h = hadamard()
    assert torch.equal(h @ h.T, torch.eye(256, device="cuda"))
    rows = 0
    # Redo two rows per projection from BF16 with CPU FP64, independent of GPU quantization.
    mismatches = 0
    max_error = 0.0
    with safe_open(SRC, framework="pt") as f, safe_open(DST, framework="pt") as g:
        cpu_h = h.cpu().double()
        for key in sorted(KEYS):
            mat = f.get_tensor(key)
            indices = [0, mat.shape[0] - 1]
            rotated = (mat[indices].double().reshape(-1, 256) @ cpu_h).reshape(2, -1)
            ref_s = rotated.abs().amax(1, keepdim=True).clamp_min(1e-9) / 127
            actual_s = g.get_tensor(key + "_scale")[indices].double()
            max_error = max(max_error, float((actual_s / ref_s - 1).abs().max()))
            code = g.get_tensor(key)[indices]
            ref = (rotated / ref_s).round()
            assert float((code - ref).abs().max()) <= 1
            mismatches += int((code != ref).sum())
            rows += ref.numel()
        assert max_error < 1e-5
        for key in set(f.keys()) - KEYS:
            assert torch.equal(f.get_tensor(key), g.get_tensor(key))
    max_rot = 0
    for k in (2560, 4096, 9728):
        x = torch.randn(17, k, device="cuda")
        x[0].zero_()
        q, s = d.pack(x)
        ref = (x.view(-1, 256) @ h).view_as(x)
        unit = ref.abs().amax(1, keepdim=True).clamp_min(1e-9) / 127
        torch.testing.assert_close(s, unit, atol=1e-8, rtol=1e-5)
        max_rot = max(max_rot, int((q - (ref / unit).round()).abs().max()))
        assert max_rot <= 1
        w = torch.randint(-127, 128, (512, k), device="cuda", dtype=torch.int8)
        scales = torch.rand(512, 1, device="cuda")
        for m in (1, 17):
            start = 1 if m == 1 else 0
            a = q[start : start + m]
            sx = s[start : start + m]
            z = d.linear((a, sx), (w, scales))
            expected = (a.cpu().int() @ w.cpu().int().T).cuda().float() * sx * scales.T
            assert torch.equal(z, expected)
    model = Qwen(cap=512)
    tok = tokenizer()
    ids = encode(
        tok,
        "List the first 8 prime numbers. Output only the numbers separated by commas.",
    )
    model.graph()
    out, _, _ = model.generate(ids, 48)
    answer = tok.decode(out)
    assert answer.replace(" ", "") == "2,3,5,7,11,13,17,19"
    # Teacher force the same steps by re-running the entire prefix, no cache.
    hits = 0
    for j in range(len(out)):
        picked = (
            model.forward(torch.tensor(ids + out[:j], device="cuda")).argmax(-1).item()
        )
        hits += int(picked == out[j])
    assert hits == len(out)
    result = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "fp64_sample_codes": rows,
        "code_diff_by_one": mismatches,
        "max_relative_scale_error": max_error,
        "unmodified_tensors": 146,
        "max_activation_code_delta": max_rot,
        "exact_integer_cases": 6,
        "cached_vs_full_matched": hits,
        "cached_vs_full_count": len(out),
        "answer": answer,
    }
    print(result)
    (BASE / "work/check-cr.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        validate()
