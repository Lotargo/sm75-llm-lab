"""Qwen3 4B dense inference harness linking the original Strata CUDA kernels."""

import argparse
import ctypes as C
import json

import torch
import torch.nn.functional as F
from convert_cr import BASE, DST, META, SRC, W4DST, W4META
from safetensors import safe_open
from tokenizers import Tokenizer


class Device:
    def __init__(self):
        self.dll = C.CDLL(str(BASE / "work/strata_cr.dll"))
        for name, pointers, ints in [
            ("cr_norm", 2, 2),
            ("silu", 1, 1),
            ("pack", 4, 2),
            ("mv", 5, 2),
            ("head", 4, 2),
        ]:
            f = getattr(self.dll, name)
            f.argtypes = [C.c_void_p] * pointers + [C.c_int] * ints + [C.c_void_p]
            f.restype = C.c_int

    def launch(self, name, tensors, *args):
        stream = torch.cuda.current_stream().cuda_stream
        if not stream:
            raise ValueError("Use a non-default CUDA stream")
        rc = getattr(self.dll, name)(*(t.data_ptr() for t in tensors), *args, stream)
        if rc:
            raise RuntimeError(f"{name}: CUDA {rc}")

    def norm(self, x, w):
        assert x.dtype == w.dtype == torch.float32 and w.numel() == x.shape[-1]
        y = x.contiguous().clone()
        self.launch("cr_norm", [y, w], y.numel() // y.size(-1), y.size(-1))
        return y

    def pack(self, x):
        assert x.ndim == 2 and x.dtype == torch.float32 and x.size(1) % 256 == 0
        m, k = x.shape
        y = x.contiguous()
        tmp = torch.empty_like(y)
        q = torch.empty_like(y, dtype=torch.int8)
        s = y.new_empty((m, 1))
        self.launch("pack", [y, tmp, q, s], m, k)
        return q, s

    def linear(self, packed, weight):
        x, s = packed
        w, sc = weight
        m, k = x.shape
        n = w.size(0)
        assert w.shape == (n, k) and x.dtype == w.dtype == torch.int8
        if m == 1:
            y = s.new_empty((1, n))
            self.launch("mv", [x, w, s, sc, y], n, k)
            return y
        # Keep the inner product in INT32. Padding is removed before rescaling.
        pad = (-m) % 16
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        return torch._int_mm(x, w.T)[:m].float() * s * sc.T

    def lm_head(self, x, w):
        assert (
            x.shape == (1, 2560)
            and w.shape == (151936, 2560)
            and w.dtype == torch.bfloat16
        )
        y = x.new_empty((1, w.size(0)))
        self.launch(
            "head",
            [x, w, torch.empty_like(x, dtype=torch.bfloat16), y],
            w.size(0),
            w.size(1),
        )
        return y


class Device4(Device):
    """Require the packed SM75 kernel. Never fall back to INT8."""

    def __init__(self):
        super().__init__()
        import comfy_kitchen.backends.cuda as ck

        self.ck = ck
        if torch.cuda.get_device_capability() != (7, 5):
            raise RuntimeError("This test requires SM75")

    def pack(self, x):
        assert x.ndim == 2 and x.dtype == torch.float32 and x.size(1) % 256 == 0
        return self.ck.quantize_convrot_w4a4_weight(x, convrot_groupsize=256)

    def linear(self, packed, weight):
        x, s = packed
        w, sc = weight
        assert x.shape[1] == w.shape[1] and x.dtype == w.dtype == torch.int8
        out = self.ck._int4_linear_turing(x, w, s, sc, None, torch.float32)
        if out is None:
            raise RuntimeError(
                "Native packed Turing INT4 kernel rejected these dimensions"
            )
        return out


def config():
    cfg = json.loads((SRC.parent / "config.json").read_text(encoding="utf8"))
    assert [
        cfg[k]
        for k in (
            "hidden_size",
            "head_dim",
            "num_hidden_layers",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "rope_theta",
            "rms_norm_eps",
            "tie_word_embeddings",
            "vocab_size",
        )
    ] == [2560, 128, 36, 9728, 32, 8, 1e6, 1e-6, True, 151936]
    return cfg


def rope_tables(length):
    angles = torch.outer(
        torch.arange(length, device="cuda").float(),
        1.0 / (1e6 ** (torch.arange(0, 128, 2, device="cuda").float() / 128)),
    )
    return angles.cos()[:, None, :], angles.sin()[:, None, :]


def rotate(x, c, s):
    a, b = x.chunk(2, -1)
    return torch.cat((a * c - b * s, b * c + a * s), dim=-1)


def encode(tok, text):
    return tok.encode(
        "<|im_start|>user\n"
        + text
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ).ids


def tokenizer():
    return Tokenizer.from_file(str(SRC.parent / "tokenizer.json"))


class Qwen:
    def __init__(self, cap=2560, w4a4=False, source=None):
        config()
        self.gpu = Device4() if w4a4 else Device()
        self.cap = cap
        self.cos, self.sin = rope_tables(cap)
        self.pos = torch.arange(cap, device="cuda")
        self.embed = None
        self.blocks = []
        with (
            source
            if source is not None
            else safe_open(W4DST if w4a4 else DST, framework="pt")
        ) as f:
            assert len(f.keys()) == 902
            self.embed = f.get_tensor("model.embed_tokens.weight").cuda()
            self.last = f.get_tensor("model.norm.weight").cuda().float()
            for i in range(36):
                prefix = f"model.layers.{i}."
                b = {}
                for key in (
                    "input_layernorm",
                    "post_attention_layernorm",
                    "self_attn.q_norm",
                    "self_attn.k_norm",
                ):
                    b[key] = f.get_tensor(prefix + key + ".weight").cuda().float()
                for suffix in (
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                ):
                    name = prefix + suffix + "."
                    assert json.loads(
                        bytes(f.get_tensor(name + "comfy_quant").tolist())
                    ) == (W4META if w4a4 else META)
                    w = f.get_tensor(name + "weight").cuda()
                    sc = f.get_tensor(name + "weight_scale").cuda()
                    assert (
                        sc.shape == ((w.size(0),) if w4a4 else (w.size(0), 1))
                        and sc.dtype == torch.float32
                    )
                    n, k = {
                        "self_attn.q_proj": (4096, 2560),
                        "self_attn.k_proj": (1024, 2560),
                        "self_attn.v_proj": (1024, 2560),
                        "self_attn.o_proj": (2560, 4096),
                        "mlp.gate_proj": (9728, 2560),
                        "mlp.up_proj": (9728, 2560),
                        "mlp.down_proj": (2560, 9728),
                    }[suffix]
                    if w.dtype != torch.int8 or w.shape != (n, k // 2 if w4a4 else k):
                        raise ValueError(f"Incorrect projection layout {name}")
                    b[suffix] = (w, sc)
                self.blocks.append(b)
        self.kv = torch.zeros((36, 2, cap, 8, 128), device="cuda", dtype=torch.float16)

    def forward(self, ids, step=None, collect=None):
        d = self.gpu
        t = ids.shape[0]
        assert t <= self.cap
        h = F.embedding(ids, self.embed).float()
        if step is None:
            c, s = self.cos[:t], self.sin[:t]
        else:
            assert t == 1
            c = self.cos.index_select(0, step)
            s = self.sin.index_select(0, step)
            mask = (self.pos > step).view(1, 1, -1)
        for i, b in enumerate(self.blocks):
            qin = d.pack(d.norm(h, b["input_layernorm"]))
            q = d.linear(qin, b["self_attn.q_proj"]).view(t, 32, 128)
            k = d.linear(qin, b["self_attn.k_proj"]).view(t, 8, 128)
            v = d.linear(qin, b["self_attn.v_proj"]).view(t, 8, 128).half()
            q = rotate(d.norm(q, b["self_attn.q_norm"]), c, s).half()
            k = rotate(d.norm(k, b["self_attn.k_norm"]), c, s).half()
            kk, vv = self.kv[i].unbind(0)
            if step is None:
                kk[:t].copy_(k)
                vv[:t].copy_(v)
                a = F.scaled_dot_product_attention(
                    q.transpose(0, 1)[None],
                    k.repeat_interleave(4, dim=1).transpose(0, 1)[None],
                    v.repeat_interleave(4, dim=1).transpose(0, 1)[None],
                    is_causal=True,
                )
                a = a[0].transpose(0, 1).reshape(t, 4096).float()
            else:
                kk.index_copy_(0, step, k)
                vv.index_copy_(0, step, v)
                scores = torch.bmm(q.view(8, 4, 128), kk.permute(1, 2, 0)) * (128**-0.5)
                scores.masked_fill_(mask, float("-inf"))
                a = (
                    torch.bmm(scores.softmax(-1), vv.transpose(0, 1))
                    .view(1, 4096)
                    .float()
                )
            h = h + d.linear(d.pack(a), b["self_attn.o_proj"])
            ff = d.pack(d.norm(h, b["post_attention_layernorm"]))
            g = d.linear(ff, b["mlp.gate_proj"])
            u = d.linear(ff, b["mlp.up_proj"])
            d.launch("silu", [g], g.numel())
            h = h + d.linear(d.pack(g * u), b["mlp.down_proj"])
            if collect is not None:
                collect.append(h.clone())
        y = d.norm(h if collect is not None else h[-1:], self.last)
        if collect is not None:
            return y
        return d.lm_head(y, self.embed)

    def graph(self):
        self.token = torch.zeros(1, dtype=torch.long, device="cuda")
        self.index = torch.zeros_like(self.token)
        for _ in range(3):
            self.forward(self.token, self.index)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g, stream=torch.cuda.current_stream()):
            self.logits = self.forward(self.token, self.index)
            self.token.copy_(self.logits.argmax(-1))
            self.index.add_(1)
        self.kv.zero_()

    def generate(self, prompt, limit=128, stop=True):
        assert 0 < len(prompt) and len(prompt) + limit <= self.cap and limit > 0
        inp = torch.tensor(prompt, device="cuda")
        out = torch.empty(limit, dtype=torch.long, device="cuda")
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        self.index.fill_(len(prompt))
        ev[0].record()
        logits = self.forward(inp)
        self.token.copy_(logits.argmax(-1))
        out[:1].copy_(self.token)
        ev[1].record()
        end = limit
        for j in range(1, limit):
            if stop and self.token.item() in (151643, 151645):
                end = j - 1
                break
            self.g.replay()
            out[j : j + 1].copy_(self.token)
        ev[2].record()
        ev[2].synchronize()
        return out[:end].tolist(), ev[0].elapsed_time(ev[1]), ev[1].elapsed_time(ev[2])


@torch.inference_mode()
def smoke(w4a4=False):
    tok = tokenizer()
    model = Qwen(w4a4=w4a4)
    print("loaded", torch.cuda.memory_allocated() / 2**20, flush=True)
    model.graph()
    print("captured", flush=True)
    for msg in [
        "List the first 8 prime numbers. Output only the numbers separated by commas.",
        "Сколько будет 37 умножить на 12? Напиши только число.",
    ]:
        ids = encode(tok, msg)
        tokens, pp, tg = model.generate(ids, 64)
        print(
            len(ids),
            len(tokens),
            round(pp, 2),
            round(tg, 2),
            ascii(tok.decode(tokens)),
            flush=True,
        )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        parser = argparse.ArgumentParser()
        parser.add_argument("--w4a4", action="store_true")
        smoke(parser.parse_args().w4a4)
