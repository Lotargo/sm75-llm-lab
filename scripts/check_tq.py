"""Compare Viterbi encoders, native unpacking and GEMV with the Strata scalar reference."""

import json

import numpy as np
import torch
from convert_tq import BASE, FF, MODEL, PART, SRC, h128, signs
from safetensors import safe_open
from tq_runtime import Trellis
from trellis import Codec


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    torch.manual_seed(38)
    codec = Codec()
    runtime = Trellis()
    tests = []
    final = MODEL.exists()
    with safe_open(SRC, framework="pt") as src:
        for i in [0, 17, 35] if final else [0]:
            for name, k in FF.items():
                stem = f"model.layers.{i}.{name}."
                with safe_open(
                    MODEL if final else PART / (stem + "safetensors"), framework="pt"
                ) as f:
                    q = f.get_tensor(stem + "tq" if final else "q")
                    sig = signs(i, k == 7)
                    if final:
                        assert torch.equal(f.get_tensor(stem + "sign"), sig)
                    q = q.reshape(-1, len(sig) // 128, 2 + 4 * k)
                    x = src.get_tensor(stem + "weight")
                    assert tuple(x.shape) == (len(q), len(sig))
                    ids = [0, len(q) // 2, len(q) - 1]
                    w = (x[ids].float() * sig).reshape(-1, 128)
                    rot = (w.cuda() @ h128().cuda()).cpu().numpy()
                    block = q[ids].flatten(0, 1).numpy()
                    a, _ = codec.encode(rot, k, False)
                    b, _ = codec.encode(rot, k)
                    assert np.array_equal(a, b) and np.array_equal(b, block)
                    unpacked = codec.decode(q.flatten(0, 1).numpy(), k)
                    r = torch.from_numpy(unpacked).view_as(x)
                    packed = q.cuda()
                    assert torch.equal(runtime.apply(packed).cpu(), r)
                    z = torch.randn(1, len(sig), device="cuda")
                    actual = runtime.apply(packed, z).cpu()
                    expected = z.cpu().double() @ r.double().T
                    rel = (
                        torch.linalg.norm(actual - expected)
                        / torch.linalg.norm(expected)
                    ).item()
                    assert rel < 1e-5, rel
                    tests.append(
                        {
                            "name": stem,
                            "exact_encoded_blocks": len(block),
                            "exact_decoded_weights": r.numel(),
                            "gemv_rel_l2": rel,
                        }
                    )
                    print(tests[-1], flush=True)
    (BASE / ("work/tq-check.json" if final else "work/tq-preview.json")).write_text(
        json.dumps(tests, indent=2)
    )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
