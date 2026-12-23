"""Independent FP32 teacher pass, then compare the rotated model at identical positions."""

import json
import math
import sys

import torch
import torch.nn.functional as F
from convert_cr import BASE, SRC
from qwen_cr import Device, Device4, Qwen, tokenizer
from safetensors import safe_open

TEXT = (
    "Для сравнения двух языковых моделей мы подаём одинаковый текст и смотрим, "
    "какова вероятность следующего слова. Вчера поезд пришёл на станцию в семь часов. "
    "Утром пассажиры увидели снег на крышах домов и лёд на реке.\n"
    "Write a Python function that returns all prime numbers less than n.\n"
    "def primes(n):\n    return [k for k in range(2, n) if all(k % i for i in range(2, int(k ** 0.5) + 1))]\n"
    "Find the sum of 18 and 24. The sum is 42. A triangle has three sides.\n"
    "Четыре человека купили по два билета. Всего они купили восемь билетов.\n"
) * 2
OUT = BASE / "work"


def norm(x, w):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w


def ref(ids):
    # Load a single layer at a time so the original fits on the 8 GiB GPU.
    t = len(ids)
    angles = torch.arange(t, device="cuda").view(-1, 1) * 1e6 ** (
        -torch.arange(64, device="cuda").float() / 64
    )
    angle = torch.cat([angles, angles], -1)[:, None, :]
    co, sn = angle.cos(), angle.sin()

    def apply(x):
        return x * co + torch.cat((-x[..., 64:], x[..., :64]), -1) * sn

    with safe_open(SRC, framework="pt") as f:
        emb = f.get_tensor("model.embed_tokens.weight")
        h = emb[ids].cuda().float()
        states = []
        for i in range(36):

            def weight(k, i=i):
                return f.get_tensor(f"model.layers.{i}.{k}.weight").cuda().float()

            def proj(x, k):
                return F.linear(x, weight(k))

            z = norm(h, weight("input_layernorm"))
            q = apply(
                norm(
                    proj(z, "self_attn.q_proj").view(t, 32, 128),
                    weight("self_attn.q_norm"),
                )
            )
            k = apply(
                norm(
                    proj(z, "self_attn.k_proj").view(t, 8, 128),
                    weight("self_attn.k_norm"),
                )
            )
            v = proj(z, "self_attn.v_proj").view(t, 8, 128)
            scores = torch.einsum(
                "thd,shd->hts", q, k.repeat_interleave(4, 1)
            ) / math.sqrt(128)
            scores.masked_fill_(
                torch.ones(t, t, dtype=torch.bool, device="cuda").triu(1), float("-inf")
            )
            a = torch.einsum(
                "hts,shd->thd", scores.softmax(-1), v.repeat_interleave(4, 1)
            )
            h = h + proj(a.reshape(t, 4096), "self_attn.o_proj")
            z = norm(h, weight("post_attention_layernorm"))
            h = h + proj(
                F.silu(proj(z, "mlp.gate_proj")) * proj(z, "mlp.up_proj"),
                "mlp.down_proj",
            )
            states.append(h.cpu())
        y = norm(h, f.get_tensor("model.norm.weight").cuda().float())
        return states, y.cpu()


def unpack(q):
    return torch.stack(((q << 4) >> 4, q >> 4), -1).flatten(1)


class Control(Device):
    """Quality only. Expand the INT4 codes for an exact INT8 dot product."""

    def __init__(self, mode):
        super().__init__()
        self.weights4 = mode in ("w4a8", "w4check")
        self.act4 = Device4() if mode in ("w8a4", "w4check") else None

    def pack(self, x):
        if self.act4 is None:
            return super().pack(x)
        q, s = self.act4.pack(x)
        return unpack(q), s[:, None]

    def linear(self, packed, weight):
        w, s = weight
        if self.weights4:
            w, s = unpack(w), s[:, None]
        return super().linear(packed, (w, s))


@torch.inference_mode()
def main(mode):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    ids = tokenizer().encode(TEXT).ids[:256]
    if mode == "ref":
        t, y = ref(ids)
        torch.save((t, y, ids), OUT / "ref.pt")
        print("reference positions", len(ids))
        return
    states, y, ref_ids = torch.load(
        OUT / "ref.pt", map_location="cpu", weights_only=True
    )
    assert ids == ref_ids
    from convert_tq import FF

    selections = {
        "tq": list(FF),
        "tqdown": ["mlp.down_proj"],
        "tqgate": ["mlp.gate_proj"],
        "tqup": ["mlp.up_proj"],
        "tqpair": ["mlp.gate_proj", "mlp.up_proj"],
    }
    assert mode in ("w4", "cr", "w4a8", "w8a4", "w4check", *selections)
    w4 = mode in ("w4", "w4a8", "w4check")
    model = Qwen(cap=512, w4a4=w4, tq=selections.get(mode))
    if mode in ("w4a8", "w8a4", "w4check"):
        model.gpu = Control(mode)
    observed = []
    z = model.forward(torch.tensor(ids, device="cuda"), collect=observed)
    diff = []
    for i, (r, h) in enumerate(zip(states, observed, strict=True)):
        q = h.cpu()
        diff.append(
            {
                "layer": i,
                "relative_l2": float(
                    torch.linalg.vector_norm(q - r) / torch.linalg.vector_norm(r)
                ),
                "cosine": F.cosine_similarity(q, r).mean().item(),
            }
        )

    # Both use the same FP32 readout here to isolate the transformer vs the reference.
    def logits(y):
        return torch.cat(
            [F.linear(y.cuda(), b.float()).cpu() for b in model.embed.split(4096)], -1
        )

    a = logits(y)[:-1].log_softmax(-1)
    b = logits(z)[:-1].log_softmax(-1)
    truth = torch.tensor(ids[1:])
    d = {
        "text": TEXT,
        "token_ids": ids,
        "positions": len(truth),
        "layers": diff,
        "top1_equal": int((a.argmax(-1) == b.argmax(-1)).sum()),
        "ref_top1_in_cr_top5": int(
            (a.argmax(-1)[:, None] == b.topk(5).indices).any(-1).sum()
        ),
        "mean_kl": (a.exp() * (a - b)).sum(-1).mean().item(),
        "nll_ref": F.nll_loss(a, truth).item(),
        "nll_cr": F.nll_loss(b, truth).item(),
    }
    assert torch.isfinite(b).all() and torch.isfinite(a).all()
    (OUT / ("quality.json" if mode == "cr" else f"quality-{mode}.json")).write_text(
        json.dumps(d, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print({k: v for k, v in d.items() if k not in ("layers", "text", "token_ids")})
    print(diff[-1])


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        for arg in sys.argv[1:]:
            print(arg, flush=True)
            main(arg)
            torch.cuda.empty_cache()
