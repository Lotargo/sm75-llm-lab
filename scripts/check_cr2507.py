"""Independently verify two rows of every converted matrix against 2507 BF16."""

from contextlib import ExitStack

import torch
from compare_cr2507 import WORK, load, save
from convert_cr import IN_DIR, KEYS, cr_path, hadamard
from safetensors import safe_open


def check():
    torch.set_num_threads(2)
    index = load(IN_DIR / "model.safetensors.index.json")["weight_map"]
    h = hadamard("cpu").double()
    assert torch.equal(h @ h.T, torch.eye(256))
    results = {}
    with ExitStack() as stack:

        def opened(path):
            return stack.enter_context(safe_open(path, framework="pt"))

        files = {name: opened(IN_DIR / name) for name in set(index.values())}
        for four, level in [(False, 127), (True, 7)]:
            dst = opened(cr_path(four, True))
            worst = 0.0
            count = diffcount = same = 0
            for key, shard in index.items():
                source = files[shard].get_tensor(key)
                if key not in KEYS:
                    assert torch.equal(source, dst.get_tensor(key))
                    same += 1
                    continue
                x = source[[0, -1]].double()
                y = (x.reshape(-1, 256) @ h).view_as(x)
                s = y.abs().amax(1, keepdim=True) / level
                actual = dst.get_tensor(key + "_scale")[[0, -1]].reshape(2, 1).double()
                worst = max(worst, (actual / s - 1).abs().max().item())
                c = dst.get_tensor(key)[[0, -1]]
                if four:
                    b = c.view(torch.uint8).int()
                    c = (torch.stack([b % 16, b // 16], -1).flatten(1) + 8) % 16 - 8
                delta = (c - (y / s).round()).abs()
                assert delta.max().item() <= 1, key
                count += c.numel()
                diffcount += delta.count_nonzero().item()
            assert same == 146 and worst < 1e-5
            results["w4" if four else "int8"] = {
                "checked": count,
                "unit_differences": diffcount,
                "max_scale_relative_error": worst,
                "unchanged": same,
            }
    print(results)
    save(WORK / "checks.json", results)


if __name__ == "__main__":
    check()
