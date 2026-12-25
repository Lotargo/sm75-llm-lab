"""Unit tests for Strata Studio core modules."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from core.config import (
    LaunchConfig,
    build_engine_args,
    build_serve_config,
    format_command_preview,
    parse_env_text,
    validate_config,
)
from core.models import (
    CATEGORY_NAMES,
    ensure_library_dirs,
    resolve_stored_path,
    scan_library,
    to_stored_path,
)
from core.snippets import (
    build_opencode_dict,
    custom_provider_text,
    opencode_json,
    python_snippet,
    rust_snippet,
    typescript_snippet,
    write_opencode_config,
)


class CoreTests(unittest.TestCase):
    def test_strict_category_scan_ignores_root_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "my_custom_models_name"
            ensure_library_dirs(root)
            # Loose file in root MUST be ignored
            loose = root / "loose-model.gguf"
            loose.write_bytes(b"GGUF")

            # Valid categorized assets
            ckpt = root / "checkpoints" / "trunk40.gguf"
            ckpt.write_bytes(b"GGUF")
            ovl = root / "dense_overlays" / "dense-mixed-v1.gguf"
            ovl.write_bytes(b"GGUF")
            ple = root / "ple" / "part2.gguf"
            ple.write_bytes(b"GGUF")
            pack = root / "packs" / "my-pack"
            pack.mkdir()
            (pack / "index.txt").write_text("ok", encoding="utf-8")
            tok = root / "tokenizers" / "my-tok"
            tok.mkdir()
            (tok / "vocab.json").write_text("{}", encoding="utf-8")
            mtp = root / "mtp" / "my-mtp"
            mtp.mkdir()
            (mtp / "meta.json").write_text("{}", encoding="utf-8")
            prof = root / "profiles" / "neutral.bin"
            prof.write_bytes(b"\x00" * 16)
            vis = root / "vision" / "mmproj-BF16.gguf"
            vis.write_bytes(b"GGUF")

            lib = scan_library(root)
            self.assertEqual(lib.missing_dirs, [])
            self.assertEqual(lib.ignored_root_files, ["loose-model.gguf"])
            self.assertEqual([p.name for p in lib.get("checkpoints")], ["trunk40.gguf"])
            self.assertEqual([p.name for p in lib.get("packs")], ["my-pack"])
            self.assertEqual([p.name for p in lib.get("tokenizers")], ["my-tok"])
            self.assertEqual([p.name for p in lib.get("dense_overlays")], ["dense-mixed-v1.gguf"])
            self.assertEqual([p.name for p in lib.get("embeddings")], [])
            self.assertEqual([p.name for p in lib.get("ple")], ["part2.gguf"])
            self.assertEqual([p.name for p in lib.get("mtp")], ["my-mtp"])
            self.assertEqual([p.name for p in lib.get("profiles")], ["neutral.bin"])
            self.assertEqual([p.name for p in lib.get("vision")], ["mmproj-BF16.gguf"])
            self.assertEqual(len(CATEGORY_NAMES), 10)

    def test_relative_path_portability(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "models"
            ckpt = root / "checkpoints" / "a.gguf"
            ckpt.parent.mkdir(parents=True)
            ckpt.write_bytes(b"x")
            rel = to_stored_path(str(ckpt), str(root))
            self.assertEqual(rel, "checkpoints/a.gguf")
            new_root = Path(td) / "moved_models"
            self.assertEqual(
                Path(resolve_stored_path(rel, str(new_root))),
                new_root / "checkpoints" / "a.gguf",
            )

    def test_build_engine_args_with_embd_same_as_dense(self):
        cfg = LaunchConfig(
            models_dir="C:/models",
            pack_dir="packs/qwen4-35b-a3b",
            native_gguf="checkpoints/trunk40.gguf",
            dense_gguf="dense_overlays/dense-mixed-v1.gguf",
            embd_same_as_dense=True,
            ple_gguf="ple/part2.gguf",
            mtp_dir="mtp/qwen4-mtp",
            use_mtp=True,
            spec=4,
            spec_min_p=0.5,
            max_context=131072,
            kv_type="int8",
            kv_resident=16384,
            resident_budget_gib=14.66,
            extra_args="--deterministic",
        )
        args = build_engine_args(cfg)
        self.assertIn("--native-dense-gguf", args)
        self.assertIn("--embd-gguf", args)
        ei = args.index("--embd-gguf")
        di = args.index("--native-dense-gguf")
        self.assertEqual(args[ei + 1], args[di + 1])
        self.assertIn("--mtp", args)
        self.assertIn("--kv-resident", args)
        self.assertIn("--deterministic", args)

    def test_serve_config_and_env(self):
        cfg = LaunchConfig(
            models_dir="C:/models",
            pack_dir="packs/demo",
            tokenizer_dir="tokenizers/demo",
            native_gguf="checkpoints/trunk40.gguf",
            vision_gguf="vision/mmproj-BF16.gguf",
            model_id="demo-model",
            extra_env="# comment\nFOO=bar\nNUM=42",
        )
        data = build_serve_config(cfg)
        self.assertEqual(data["model_name"], "demo-model")
        self.assertEqual(data["env"], {"FOO": "bar", "NUM": "42"})
        self.assertIn("exe", data["vision"])
        self.assertTrue(data["vision"]["exe"].endswith("strata-vision.exe"))
        self.assertTrue(data["vision"]["mmproj"].endswith("mmproj-BF16.gguf"))
        self.assertTrue(data["vision"]["model"].endswith("trunk40.gguf"))
        self.assertFalse(data["vision"]["gpu"])
        self.assertNotIn("max_tokens", data["vision"])
        cfg.vision_gpu = True
        cfg.vision_max_tokens = 768
        data_gpu = build_serve_config(cfg)
        self.assertTrue(data_gpu["vision"]["gpu"])
        self.assertEqual(data_gpu["vision"]["max_tokens"], 768)
        self.assertIn("FOO=bar", format_command_preview(cfg))
        with self.assertRaises(ValueError):
            parse_env_text("INVALID_LINE")

    def test_dflash2_args_and_native_head(self):
        cfg = LaunchConfig(
            models_dir="C:/models",
            pack_dir="packs/qwen4-35b-a3b",
            native_gguf="checkpoints/trunk40.gguf",
            dflash2_pack="dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack",
            use_dflash2=True,
            dflash2_native_head=True,
            dflash2_conf=0.35,
            spec=6,
        )
        args = build_engine_args(cfg)
        self.assertIn("--draft", args)
        self.assertIn("dflash2", args)
        self.assertIn("--draft-tap", args)
        self.assertIn("block-input", args)
        self.assertIn("--draft-fallback", args)
        self.assertIn("none", args)
        self.assertNotIn("--mtp", args)
        data = build_serve_config(cfg)
        self.assertEqual(data["env"].get("STRATA_DF2_HEAD"), "native")
        self.assertIn("STRATA_DF2_HEAD=native", format_command_preview(cfg))

    def test_snippets_and_opencode_merge_backup(self):
        cfg = LaunchConfig(
            model_id="qwen-test",
            host="0.0.0.0",
            port=9001,
            api_key="secret123",
            max_context=32768,
        )
        oc = build_opencode_dict(cfg)
        self.assertEqual(oc["model"], "strata/qwen-test")
        model_entry = oc["providers"]["strata"]["models"]["qwen-test"]
        self.assertEqual(model_entry["capabilities"]["reasoning"]["effort"], ["low", "high", "xhigh"])
        self.assertIn("xhigh", [v["id"] for v in model_entry["variants"]])
        self.assertEqual(
            oc["providers"]["strata"]["settings"]["baseURL"],
            "http://127.0.0.1:9001/v1",
        )
        self.assertIn("http://127.0.0.1:9001/v1", opencode_json(cfg))
        self.assertIn("secret123", custom_provider_text(cfg))
        self.assertIn('base_url="http://127.0.0.1:9001/v1"', python_snippet(cfg))
        self.assertIn('baseURL: "http://127.0.0.1:9001/v1"', typescript_snippet(cfg))
        self.assertIn("http://127.0.0.1:9001/v1/chat/completions", rust_snippet(cfg))

        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "opencode.json"
            target.write_text(
                json.dumps({"providers": {"other": {"name": "KeepMe"}}}),
                encoding="utf-8",
            )
            dest, bak = write_opencode_config(cfg, target)
            self.assertEqual(dest, target)
            self.assertIsNotNone(bak)
            self.assertTrue(bak.is_file())
            merged = json.loads(target.read_text(encoding="utf-8"))
            self.assertIn("other", merged["providers"])
            self.assertIn("strata", merged["providers"])

    def test_validate_rejects_public_host_without_key(self):
        cfg = LaunchConfig(host="0.0.0.0", api_key="")
        errs = validate_config(cfg)
        self.assertTrue(any("0.0.0.0" in e for e in errs))

    def test_ui_theme_preserves_last_state(self):
        from unittest.mock import patch
        import core.config as cfg_mod

        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "settings.json"
            with patch.object(cfg_mod, "settings_file", return_value=sf):
                self.assertEqual(cfg_mod.load_ui_theme(), "minimal")
                self.assertEqual(cfg_mod.load_ui_language(), "en")
                self.assertEqual(LaunchConfig().profile_name, "")
                cfg_mod.save_last_state(LaunchConfig(model_id="keep-me", port=8123))
                cfg_mod.save_ui_theme("light")
                cfg_mod.save_ui_language("ru")
                self.assertEqual(cfg_mod.load_ui_theme(), "light")
                self.assertEqual(cfg_mod.load_ui_language(), "ru")
                self.assertEqual(cfg_mod.load_last_state().model_id, "keep-me")
                cfg_mod.save_last_state(LaunchConfig(model_id="updated", port=8124))
                self.assertEqual(cfg_mod.load_ui_theme(), "light")
                self.assertEqual(cfg_mod.load_ui_language(), "ru")
                self.assertEqual(cfg_mod.load_last_state().port, 8124)
                cfg_mod.save_ui_theme("magi")
                self.assertEqual(cfg_mod.load_ui_theme(), "magi")
                cfg_mod.save_ui_theme("eva01")
                self.assertEqual(cfg_mod.load_ui_theme(), "eva01")
                cfg_mod.save_ui_theme("eva02")
                self.assertEqual(cfg_mod.load_ui_theme(), "eva02")
                cfg_mod.save_ui_theme("minimal")
                self.assertEqual(cfg_mod.load_ui_theme(), "minimal")

    def test_default_models_dir_is_portable(self):
        from unittest.mock import patch
        import core.config as cfg_mod

        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td) / "moved_portable_app"
            with patch.object(cfg_mod, "app_root", return_value=fake_root):
                self.assertEqual(cfg_mod.default_models_dir(), fake_root / "models")
                cfg = LaunchConfig(models_dir="", pack_dir="packs/demo")
                self.assertEqual(cfg_mod.resolve_models_dir(cfg), fake_root / "models")
                args = build_engine_args(cfg)
                self.assertIn("--pack", args)
                pi = args.index("--pack")
                self.assertEqual(Path(args[pi + 1]), fake_root / "models" / "packs" / "demo")

                custom = LaunchConfig(models_dir=str(Path(td) / "ext_models"), pack_dir="packs/demo")
                self.assertEqual(cfg_mod.resolve_models_dir(custom), Path(td) / "ext_models")

                extra_cfg = LaunchConfig(
                    models_dir="",
                    extra_args="--mtp-q4 head --mtp-draft-vocab dflash2/draft_vocab_cyrillic.bin",
                )
                extra_args = build_engine_args(extra_cfg)
                vi = extra_args.index("--mtp-draft-vocab")
                self.assertEqual(
                    Path(extra_args[vi + 1]),
                    fake_root / "models" / "dflash2" / "draft_vocab_cyrillic.bin",
                )

    def test_i18n_completeness_and_switching(self):
        from core.i18n import STRINGS, set_lang, tr

        self.assertGreater(len(STRINGS), 80)
        for key, entry in STRINGS.items():
            self.assertIn("en", entry, f"Missing 'en' for {key}")
            self.assertIn("ru", entry, f"Missing 'ru' for {key}")
            self.assertTrue(entry["en"].strip(), f"Empty 'en' for {key}")
            self.assertTrue(entry["ru"].strip(), f"Empty 'ru' for {key}")

        set_lang("en")
        self.assertEqual(tr("header.settings"), "Settings")
        set_lang("ru")
        self.assertEqual(tr("header.settings"), "Настройки")
        set_lang("en")


if __name__ == "__main__":
    unittest.main()
