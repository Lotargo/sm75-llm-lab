"""Comprehensive tests for Strata Forge universal converter (dense, MoE, v2 profiles, HF, imatrix, JSONL)."""

from __future__ import annotations

import array
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gguf_forge import (
    TYPES,
    Backend,
    Tensor,
    align,
    build_header,
    convert,
    default_lib,
    gguf_field,
    gguf_value,
    inspect_source,
    load_imatrix,
    load_profile,
    make_empty_custom_profile,
    parse_layer_spec,
    plan_conversion,
    read_gguf,
    sha256_file,
    verify_file,
)
from gguf_forge.cli import main as cli_main

LIB = Path(os.environ["DENSE_GGML"]) if "DENSE_GGML" in os.environ else default_lib()
PROFILES_DIR = HERE / "profiles"


def _write_gguf_fixture(path: Path, arch: str, n_layers: int, tensors_spec: list[tuple[str, tuple[int, ...], str]], extra_meta=None):
    meta = {
        "general.architecture": gguf_field(8, arch),
        "general.name": gguf_field(8, f"tiny-{arch}"),
        f"{arch}.block_count": gguf_field(4, n_layers),
        f"{arch}.embedding_length": gguf_field(4, 256),
        f"{arch}.attention.head_count": gguf_field(4, 4),
        f"{arch}.attention.head_count_kv": gguf_field(4, 2),
        f"{arch}.feed_forward_length": gguf_field(4, 512),
        "tokenizer.ggml.model": gguf_field(8, "gpt2"),
        "tokenizer.ggml.tokens": gguf_field(9, (8, ["a", "b", "c", "d"])),
        "tokenizer.ggml.merges": gguf_field(9, (8, ["a b"])),
    }
    if extra_meta:
        meta.update(extra_meta)

    rows = []
    data = bytearray()
    for name, dims, dtype in tensors_spec:
        t = Tensor(name, dims, dtype, path, 0)
        rows.append((t, dtype, len(data)))
        val = {"F32": struct.pack("<f", 0.25), "F16": b"\x00\x34", "BF16": b"\x80\x3e"}[dtype]
        data.extend(val * (t.size() // len(val)))
        pad = align(len(data)) - len(data)
        if pad:
            data.extend(bytes(pad))
    head = build_header(meta, rows, file_type=32, alignment=32)
    path.write_bytes(head + data)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        begin = len(body)
        body.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [begin, len(body)]}
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + body)


def _encode_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _make_sp_model(pieces: list[tuple[str, float, int]]) -> bytes:
    buf = bytearray()
    for piece, score, ptype in pieces:
        pb = bytearray()
        pbytes = piece.encode("utf-8")
        pb.extend(b"\x0a" + _encode_varint(len(pbytes)) + pbytes)
        pb.extend(b"\x15" + struct.pack("<f", score))
        pb.extend(b"\x18" + _encode_varint(ptype))
        buf.extend(b"\x0a" + _encode_varint(len(pb)) + pb)
    return bytes(buf)


class ForgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_layer_spec_parser(self):
        self.assertIsNone(parse_layer_spec("*", 10))
        self.assertEqual(parse_layer_spec("0-2,last-2", 10), {0, 1, 2, 8, 9})
        self.assertEqual(parse_layer_spec("first-2,odd", 6), {0, 1, 3, 5})
        self.assertEqual(parse_layer_spec("even", 5), {0, 2, 4})
        self.assertEqual(parse_layer_spec("every-3+1", 8), {1, 4, 7})
        self.assertEqual(parse_layer_spec("-1", 8), {7})
        with self.assertRaises(ValueError):
            parse_layer_spec("bad-token", 8)

    @unittest.skipUnless(LIB.exists(), "requires ggml-base")
    def test_universal_gguf_moe_and_fallbacks(self):
        src = self.root / "tiny-moe.gguf"
        specs = [
            ("token_embd.weight", (256, 4), "BF16"),
            ("output_norm.weight", (256,), "F32"),
            ("output.weight", (256, 4), "BF16"),
            ("blk.0.attn_norm.weight", (256,), "F32"),
            ("blk.0.attn_q.weight", (256, 256), "BF16"),
            ("blk.0.attn_v.weight", (256, 128), "BF16"),
            ("blk.0.attn_k.bias", (128,), "F32"),
            # Deliberately non-256-divisible width (384 = 12 * 32) to trigger fallback!
            ("blk.0.ffn_odd.weight", (384, 64), "BF16"),
            ("blk.0.ffn_gate_inp.weight", (256, 4), "BF16"),
            ("blk.0.ffn_gate_exps.weight", (256, 128, 4), "BF16"),
            ("blk.0.ffn_down_exps.weight", (256, 128, 4), "BF16"),
            ("blk.1.attn_v.weight", (256, 128), "BF16"),
            ("blk.1.ffn_down.weight", (512, 256), "BF16"),
        ]
        _write_gguf_fixture(
            src,
            "qwen3moe",
            2,
            specs,
            extra_meta={
                "qwen3moe.expert_count": gguf_field(4, 4),
                "qwen3moe.expert_used_count": gguf_field(4, 2),
            },
        )
        info, meta, ts = inspect_source(src)
        self.assertEqual(info.architecture, "qwen3moe")
        self.assertTrue(info.is_moe)
        self.assertEqual(info.expert_count, 4)

        prof = load_profile(PROFILES_DIR / "q4-k-m.json")
        plan = plan_conversion(meta, ts, info, prof)
        by_name = {e.tensor.name: e for e in plan.entries}
        self.assertEqual(by_name["blk.0.ffn_gate_inp.weight"].dst_dtype, "F32")
        self.assertEqual(by_name["blk.0.ffn_gate_exps.weight"].dst_dtype, "Q4_K")
        self.assertEqual(by_name["blk.0.attn_k.bias"].dst_dtype, "F32")
        # 384 not divisible by 256 -> fell back to Q4_0!
        self.assertEqual(by_name["blk.0.ffn_odd.weight"].dst_dtype, "Q4_0")
        self.assertTrue(by_name["blk.0.ffn_odd.weight"].is_fallback)

        out = self.root / "tiny-moe-q4km.gguf"
        events = []
        convert(src, out, prof, lib_path=LIB, threads=2, on_event=events.append, print_text=False)
        self.assertTrue(out.is_file())
        self.assertTrue(out.with_suffix(".json").is_file())
        self.assertTrue(any(e["event"] == "done" for e in events))

        # Verify in all three modes: auto (-> manifest), structure, profile
        v_auto = verify_file(out, mode="auto", print_text=False)
        self.assertTrue(v_auto.ok)
        self.assertEqual(v_auto.mode, "manifest")
        self.assertEqual(v_auto.architecture, "qwen3moe")

        v_struct = verify_file(out, mode="structure", print_text=False)
        self.assertTrue(v_struct.ok)
        self.assertEqual(v_struct.mode, "structure")

        v_prof = verify_file(out, profile=prof, mode="profile", print_text=False)
        self.assertTrue(v_prof.ok)

        # Conflict policy: rename
        rec2 = convert(src, out, prof, lib_path=LIB, threads=2, conflict="rename", print_text=False)
        self.assertEqual(rec2["output"], "tiny-moe-q4km-2.gguf")
        self.assertTrue((self.root / "tiny-moe-q4km-2.gguf").is_file())

    @unittest.skipUnless(LIB.exists(), "requires ggml-base")
    def test_hf_llama_qk_permutation_and_gemma2_sp(self):
        # 1. Synthetic Llama HF folder -> verify Q/K permutation!
        llama_dir = self.root / "tiny-llama"
        llama_dir.mkdir()
        (llama_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "llama",
                    "architectures": ["LlamaForCausalLM"],
                    "num_hidden_layers": 1,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "max_position_embeddings": 128,
                    "vocab_size": 4,
                    "rope_theta": 10000.0,
                    "rms_norm_eps": 1e-5,
                }
            )
        )
        (llama_dir / "tokenizer.model").write_bytes(
            _make_sp_model([("<unk>", 0.0, 2), ("<s>", 0.0, 3), ("</s>", 0.0, 3), ("hi", -1.0, 1)])
        )
        # Create q_proj [32, 32] where row r has constant value float(r)
        # With 2 heads of head_dim=16: head 0 rows 0..15 -> permuted order [0, 8, 1, 9, 2, 10, ...]
        q_raw = b"".join(struct.pack("<f", float(r)) * 32 for r in range(32))
        f32_32x32 = struct.pack("<f", 0.5) * (32 * 32)
        f32_4x32 = struct.pack("<f", 0.5) * (4 * 32)
        f32_32 = struct.pack("<f", 1.0) * 32
        _write_safetensors(
            llama_dir / "model.safetensors",
            {
                "model.embed_tokens.weight": ("F32", [4, 32], f32_4x32),
                "model.norm.weight": ("F32", [32], f32_32),
                "lm_head.weight": ("F32", [4, 32], f32_4x32),
                "model.layers.0.input_layernorm.weight": ("F32", [32], f32_32),
                "model.layers.0.self_attn.q_proj.weight": ("F32", [32, 32], q_raw),
                "model.layers.0.self_attn.k_proj.weight": ("F32", [32, 32], f32_32x32),
                "model.layers.0.self_attn.v_proj.weight": ("F32", [32, 32], f32_32x32),
                "model.layers.0.self_attn.o_proj.weight": ("F32", [32, 32], f32_32x32),
            },
        )
        prof_f32 = make_empty_custom_profile("all-f32", {g: "F32" for g in ("embeddings", "output", "attention", "ffn_gate_up", "ffn_down", "norms", "other")})
        out_llama = self.root / "llama-f32.gguf"
        convert(llama_dir, out_llama, prof_f32, lib_path=LIB, threads=2, print_text=False)
        meta, ts, _ = read_gguf(out_llama)
        self.assertEqual(gguf_value(meta["general.architecture"]), "llama")
        self.assertEqual(gguf_value(meta["tokenizer.ggml.model"]), "llama")
        q_t = next(t for t in ts if t.name == "blk.0.attn_q.weight")
        with out_llama.open("rb") as f:
            f.seek(q_t.offset)
            vals = array.array("f")
            vals.frombytes(f.read(q_t.size()))
        # Row 0 should be 0.0, row 1 should be 8.0, row 2 should be 1.0, row 3 should be 9.0
        self.assertEqual([vals[r * 32] for r in range(4)], [0.0, 8.0, 1.0, 9.0])

        # 2. Synthetic Gemma2 HF folder -> verify RMSNorm +1.0 shift!
        gemma_dir = self.root / "tiny-gemma2"
        gemma_dir.mkdir()
        (gemma_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "gemma2",
                    "architectures": ["Gemma2ForCausalLM"],
                    "num_hidden_layers": 1,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "max_position_embeddings": 128,
                    "vocab_size": 4,
                    "rms_norm_eps": 1e-6,
                    "attn_logit_softcapping": 50.0,
                    "final_logit_softcapping": 30.0,
                    "sliding_window": 64,
                }
            )
        )
        (gemma_dir / "tokenizer.model").write_bytes(
            _make_sp_model([("<pad>", 0.0, 3), ("<eos>", 0.0, 3), ("<bos>", 0.0, 3), ("ok", -0.5, 1)])
        )
        norm_zeros = struct.pack("<f", 0.25) * 32
        _write_safetensors(
            gemma_dir / "model.safetensors",
            {
                "model.embed_tokens.weight": ("F32", [4, 32], f32_4x32),
                "model.norm.weight": ("F32", [32], norm_zeros),
                "lm_head.weight": ("F32", [4, 32], f32_4x32),
                "model.layers.0.input_layernorm.weight": ("F32", [32], norm_zeros),
            },
        )
        out_gemma = self.root / "gemma2-f32.gguf"
        convert(gemma_dir, out_gemma, prof_f32, lib_path=LIB, threads=2, print_text=False)
        gmeta, gts, _ = read_gguf(out_gemma)
        self.assertEqual(gguf_value(gmeta["general.architecture"]), "gemma2")
        self.assertFalse(any(t.name == "output.weight" for t in gts))
        norm_t = next(t for t in gts if t.name == "output_norm.weight")
        with out_gemma.open("rb") as f:
            f.seek(norm_t.offset)
            nvals = array.array("f")
            nvals.frombytes(f.read(norm_t.size()))
        self.assertAlmostEqual(nvals[0], 1.25, places=5)

    @unittest.skipUnless(LIB.exists(), "requires ggml-base")
    def test_imatrix_and_iq2_xs(self):
        src = self.root / "tiny-im.gguf"
        _write_gguf_fixture(
            src,
            "llama",
            1,
            [
                ("token_embd.weight", (256, 4), "BF16"),
                ("output_norm.weight", (256,), "F32"),
                ("blk.0.attn_q.weight", (256, 64), "BF16"),
                ("blk.0.ffn_down.weight", (256, 64), "BF16"),
            ],
        )
        # Create a legacy binary imatrix .dat file
        im_path = self.root / "test.dat"
        with im_path.open("wb") as f:
            f.write(struct.pack("<i", 2))
            for tname in ("blk.0.attn_q.weight", "blk.0.ffn_down.weight"):
                nb = tname.encode("utf-8")
                f.write(struct.pack("<i", len(nb)) + nb)
                f.write(struct.pack("<ii", 10, 256))
                f.write(struct.pack("<256f", *([10.0 + (i % 7) for i in range(256)])))

        im = load_imatrix(im_path)
        self.assertEqual(im.tensor_count, 2)

        prof_iq2 = make_empty_custom_profile(
            "iq2-test",
            {
                "embeddings": "Q6_K",
                "attention": "IQ2_XS",
                "ffn_down": "IQ3_S",
                "norms": "F32",
            },
        )
        # Without imatrix, IQ2_XS must raise a clear error
        with self.assertRaisesRegex(ValueError, "imatrix"):
            convert(src, self.root / "fail.gguf", prof_iq2, lib_path=LIB, threads=2, print_text=False)

        # With imatrix, IQ2_XS + IQ3_S succeed cleanly!
        out = self.root / "ok-iq2.gguf"
        convert(src, out, prof_iq2, lib_path=LIB, threads=2, imatrix_path=im_path, print_text=False)
        v = verify_file(out, mode="auto", print_text=False)
        self.assertTrue(v.ok)
        self.assertEqual(v.counts["IQ2_XS"], 1)
        self.assertEqual(v.counts["IQ3_S"], 1)

    def test_cli_json_events_and_soft_bridge_inspect(self):
        # Unsupported HF architecture should inspect cleanly with needs_bridge=True
        exotic = self.root / "exotic-model"
        exotic.mkdir()
        (exotic / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "exotic_arch_v9",
                    "architectures": ["ExoticForCausalLM"],
                    "num_hidden_layers": 12,
                    "hidden_size": 512,
                }
            )
        )
        _write_safetensors(
            exotic / "model.safetensors",
            {"w": ("BF16", [16, 16], b"\x80\x3e" * 256)},
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--inspect", "--json-events", str(exotic)])
        self.assertEqual(rc, 0)
        ev = json.loads(buf.getvalue().strip())
        self.assertEqual(ev["event"], "inspect")
        self.assertTrue(ev["model"]["needs_bridge"])
        self.assertEqual(ev["model"]["architecture"], "exotic_arch_v9")

    def test_diffusion_safetensors_inspect_plan_and_verify(self):
        from gguf_forge import (
            inspect_diffusion_safetensors,
            plan_diffusion_safetensors,
            verify_safetensors_file,
        )

        # Synthetic Krea 2 safetensors header (pure stdlib test, no torch needed)
        krea = self.root / "mini-krea2.safetensors"
        raw_512 = b"\x00\x3c" * (256 * 256)
        raw_norm = struct.pack("<f", 1.0) * 256
        _write_safetensors(
            krea,
            {
                "model.diffusion_model.blocks.0.attn.wq.weight": ("F16", [256, 256], raw_512),
                "model.diffusion_model.txtfusion.refiner_blocks.0.attn.wq.weight": ("F16", [256, 256], raw_512),
                "model.diffusion_model.blocks.0.norm.weight": ("F32", [256], raw_norm),
            },
        )
        info, hdr, _ = inspect_diffusion_safetensors(krea)
        self.assertEqual(info.architecture, "krea2")
        p8 = plan_diffusion_safetensors(info, hdr, "int8_convrot")
        self.assertEqual(p8.quantized_count, 2)
        p4 = plan_diffusion_safetensors(info, hdr, "w4a4_convrot")
        self.assertEqual(p4.quantized_count, 2)
        self.assertLess(p4.total_bytes, p8.total_bytes)
        v = verify_safetensors_file(krea, print_text=False)
        self.assertTrue(v["ok"])

        # Synthetic SDXL full checkpoint: CLIP & VAE must stay untouched by default
        sdxl = self.root / "mini-sdxl.safetensors"
        _write_safetensors(
            sdxl,
            {
                "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_q.weight": ("F16", [256, 256], raw_512),
                "model.diffusion_model.label_emb.0.0.weight": ("F16", [256, 256], raw_512),
                "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight": ("F16", [256, 256], raw_512),
                "first_stage_model.decoder.conv_in.weight": ("F16", [256, 256], raw_512),
            },
        )
        sinfo, shdr, _ = inspect_diffusion_safetensors(sdxl)
        self.assertEqual(sinfo.architecture, "sdxl")
        self.assertTrue(sinfo.has_clip_vae)
        sp8 = plan_diffusion_safetensors(sinfo, shdr, "int8_convrot", quantize_clip_vae=False)
        self.assertEqual(sp8.quantized_count, 1)
        self.assertEqual(sp8.kept_count, 3)

    def test_diffusion_scaled_fp8_without_comfy_quant(self):
        from gguf_forge import (
            inspect_diffusion_safetensors,
            plan_diffusion_safetensors,
            verify_safetensors_file,
        )

        # Scaled-FP8 Krea 2 layout with .weight_scale but without .comfy_quant (Comfy-Org Krea 2 FP8)
        krea_fp8 = self.root / "mini-krea2-fp8-scaled.safetensors"
        raw_fp8 = bytes([0x38]) * (256 * 256)  # 1.0 in FP8 E4M3FN
        raw_scale = struct.pack("<f", 0.5)
        raw_norm = struct.pack("<f", 1.0) * 256
        _write_safetensors(
            krea_fp8,
            {
                "blocks.0.attn.wq.weight": ("F8_E4M3", [256, 256], raw_fp8),
                "blocks.0.attn.wq.weight_scale": ("F32", [], raw_scale),
                "txtfusion.refiner_blocks.0.attn.wq.weight": ("F8_E4M3", [256, 256], raw_fp8),
                "txtfusion.refiner_blocks.0.attn.wq.weight_scale": ("F32", [], raw_scale),
                "blocks.0.attn.qknorm.knorm.scale": ("F32", [256], raw_norm),
            },
        )
        info, hdr, _ = inspect_diffusion_safetensors(krea_fp8)
        self.assertEqual(info.architecture, "krea2")
        self.assertTrue(info.is_scaled_fp8)
        self.assertFalse(info.is_quantized)
        p8 = plan_diffusion_safetensors(info, hdr, "int8_convrot")
        self.assertEqual(p8.quantized_count, 2)
        self.assertEqual(p8.kept_count, 1)
        self.assertFalse(any(e.name.endswith(".weight_scale") for e in p8.entries))
        p4 = plan_diffusion_safetensors(info, hdr, "w4a4_convrot")
        self.assertEqual(p4.quantized_count, 2)
        self.assertEqual(p4.kept_count, 1)
        self.assertTrue(verify_safetensors_file(krea_fp8, print_text=False)["ok"])


if __name__ == "__main__":
    unittest.main()
