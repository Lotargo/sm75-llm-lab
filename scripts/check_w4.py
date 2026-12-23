"""Audit signed low-nibble-first codes and native SM75 matrix products."""

import json
from importlib.metadata import version

import torch
from convert_cr import BASE, KEYS, SRC, W4DST, hadamard
from qwen_cr import Device4, Qwen, encode, tokenizer
from safetensors import safe_open


def read_codes(x):
    # Decode on CPU with unsigned bytes, independently from the CUDA path.
    u = x.cpu().view(torch.uint8).int()
    raw = torch.stack([u % 16, u // 16], -1).flatten(1)
    return (raw + 8) % 16 - 8


@torch.inference_mode()
def validate():
    torch.set_num_threads(4)
    torch.manual_seed(127)
    d = Device4()
    h = hadamard("cpu").double()
    assert torch.equal(h @ h.T, torch.eye(256))
    rows = changed = 0
    worst = 0.0
    with safe_open(SRC, framework="pt") as src, safe_open(W4DST, framework="pt") as dst:
        for name in sorted(KEYS):
            original = src.get_tensor(name)[[0, -1]].double()
            rotated = (original.reshape(-1, 256) @ h).view_as(original)
            s = rotated.abs().amax(1) / 7
            scale = dst.get_tensor(name + "_scale")[[0, -1]].double()
            worst = max(worst, (scale / s - 1).abs().max().item())
            code = read_codes(dst.get_tensor(name)[[0, -1]])
            diff = (code - (rotated / s[:, None]).round()).abs()
            assert diff.max() <= 1
            changed += diff.count_nonzero().item()
            rows += code.numel()
        assert worst < 1e-5, worst
        for key in set(src.keys()) - KEYS:
            assert torch.equal(src.get_tensor(key), dst.get_tensor(key))
    print(rows, changed, worst, flush=True)
    tests = []
    for k, n in [(2560, 4096), (2560, 1024), (4096, 2560), (2560, 9728), (9728, 2560)]:
        w, sc = d.pack(torch.randn(n, k, device="cuda"))
        cols = torch.linspace(0, n - 1, 17).long()
        sub = read_codes(w[cols])
        for m in (1, 17, 256, 512, 2048):
            x = torch.randn(m, k, device="cuda")
            if m > 1:
                x[-1].zero_()
            q, s = d.pack(x)
            idx = torch.unique(torch.tensor([0, m // 2, m - 1]))
            rot = (x[idx].cpu().double().view(-1, 256) @ h).view(len(idx), k)
            ref = rot.abs().amax(1, keepdim=True) / 7
            qc = read_codes(q[idx])
            delta = (qc - (rot / ref.clamp_min(1e-15)).round()).abs().max().item()
            assert delta <= 1
            assert torch.allclose(
                s[idx].cpu().double(), ref.flatten(), rtol=1e-5, atol=1e-8
            )
            cpu = qc @ sub.T
            y = d.linear((q, torch.ones_like(s)), (w, torch.ones_like(sc)))
            assert torch.equal(y[idx][:, cols].cpu(), cpu)
            z = d.linear((q, s), (w, sc))
            expected = cpu.float() * s[idx, None].cpu() * sc[cols].cpu()
            torch.testing.assert_close(
                z[idx][:, cols].cpu(), expected, atol=1e-5, rtol=1e-6
            )
            tests.append(
                {"m": m, "n": n, "k": k, "checked": cpu.numel(), "max_code_diff": delta}
            )
    print(len(tests), "shapes OK", flush=True)
    tok = tokenizer()
    prompts = [
        "List the first 8 prime numbers. Output only the numbers separated by commas.",
        "Сколько будет 37 умножить на 12? Напиши только число.",
    ]
    answers = {}
    for use4 in (False, True):
        model = Qwen(w4a4=use4)
        model.graph()
        res = []
        for msg in prompts:
            ids = encode(tok, msg)
            out, _, _ = model.generate(ids, 64)
            res.append(tok.decode(out))
        answers["w4" if use4 else "cr"] = res
        del model
        torch.cuda.empty_cache()
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "comfy_kitchen": version("comfy-kitchen"),
        "fp64_sample_codes": rows,
        "code_diff_by_one": changed,
        "max_relative_scale_error": worst,
        "unmodified_tensors": 146,
        "exact_integer_cases": len(tests),
        "tests": tests,
        "prompts": prompts,
        "answers": answers,
    }
    print(ascii(answers))
    (BASE / "work/check-w4.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        validate()
