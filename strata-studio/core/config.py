"""Portable launch configuration, validation, and Strata argv/JSON builders."""

from __future__ import annotations

import json
import shlex
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core.i18n import VALID_UI_LANGUAGES, tr
from core.models import resolve_stored_path


def app_root() -> Path:
    """Directory beside the portable executable (or project root in source runs)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def default_engine_exe() -> Path:
    return app_root() / "engine" / "strata.exe"


def default_models_dir() -> Path:
    return app_root() / "models"


def bundled_terminal_dir() -> Path | None:
    """Locate Strata terminal Python modules (serve, strata_cli, strata_control, tools)."""
    candidates = [app_root() / "vendor" / "strata-terminal"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.insert(0, Path(meipass) / "vendor" / "strata-terminal")
    for cand in candidates:
        if (cand / "serve" / "server.py").is_file():
            return cand
    return None


def profiles_dir() -> Path:
    p = app_root() / "profiles"
    p.mkdir(parents=True, exist_ok=True)
    return p


def settings_file() -> Path:
    return app_root() / "settings.json"


@dataclass
class LaunchConfig:
    # Profile & model identity
    profile_name: str = ""
    model_id: str = "strata-local"
    model_name: str = ""

    # Engine & models root (all models stay outside the app directory)
    engine_exe: str = ""
    models_dir: str = ""

    # Selected assets (relative to models_dir when inside it)
    pack_dir: str = ""
    tokenizer_dir: str = ""
    native_gguf: str = ""
    ple_gguf: str = ""
    dense_gguf: str = ""
    embd_gguf: str = ""
    embd_same_as_dense: bool = False
    mtp_dir: str = ""
    dflash2_pack: str = ""
    expert_profile: str = ""
    vision_gguf: str = ""
    vision_gpu: bool = False
    vision_max_tokens: int = 0  # 0 = server default (CPU: 300, GPU: 1024)

    # Context & KV
    max_context: int = 32768
    kv_type: str = "int8"
    kv_resident: int = 0
    kv_grow: bool = False
    prefill: int = 4096

    # Memory & experts
    resident_budget_gib: float = 0.0  # 0 = auto
    expert_cache: int = 0  # 0 = auto / default
    ram_keep_gib: float = 4.0
    vram_reserve_mib: int = 640
    ple_io: str = "direct"
    pool_workers: int = 0  # 0 = auto
    prompt_cache: int = 6
    conversation_cache_mib: int = 0

    # Speculation / MTP / DFlash2
    use_mtp: bool = False
    use_dflash2: bool = False
    dflash2_conf: float = 0.35
    dflash2_native_head: bool = True
    dflash2_tap: str = "block-input"
    spec: int = 4
    spec_min_p: float = 0.5

    # Server & API
    host: str = "127.0.0.1"
    port: int = 8095
    api_key: str = ""
    any_model: bool = True
    idle_unload_s: int = 0
    open_browser: bool = False
    api_monitor: bool = False

    # Advanced raw overrides
    extra_args: str = ""
    extra_env: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LaunchConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


def resolve_engine_exe(cfg: LaunchConfig) -> Path:
    if cfg.engine_exe.strip():
        return Path(cfg.engine_exe.strip())
    return default_engine_exe()


def resolve_models_dir(cfg: LaunchConfig) -> Path:
    if cfg.models_dir.strip():
        return Path(cfg.models_dir.strip()).expanduser()
    return default_models_dir()


def _abs(val: str, cfg: LaunchConfig) -> str:
    return resolve_stored_path(val, str(resolve_models_dir(cfg)))


def resolve_effective_embd(cfg: LaunchConfig) -> str:
    if cfg.embd_same_as_dense and cfg.dense_gguf.strip():
        return _abs(cfg.dense_gguf, cfg)
    return _abs(cfg.embd_gguf, cfg)


def resolve_tokenizer_dir(cfg: LaunchConfig) -> str:
    tok = _abs(cfg.tokenizer_dir, cfg)
    if tok:
        return tok
    pack = _abs(cfg.pack_dir, cfg)
    if pack:
        cand = Path(pack) / "tokenizer"
        if cand.is_dir():
            return str(cand)
    return ""


def parse_env_text(text: str) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in text.splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#"):
            continue
        if "=" not in raw:
            raise ValueError(tr("err.env_format", raw=raw))
        k, v = raw.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(tr("err.env_empty_key", raw=raw))
        env[k] = v.strip()
    return env


def parse_extra_args(text: str) -> list[str]:
    if not text.strip():
        return []
    return shlex.split(text, posix=False)


def build_engine_args(cfg: LaunchConfig) -> list[str]:
    args: list[str] = ["--serve"]
    pack = _abs(cfg.pack_dir, cfg)
    native = _abs(cfg.native_gguf, cfg)
    dense = _abs(cfg.dense_gguf, cfg)
    embd = resolve_effective_embd(cfg)
    ple = _abs(cfg.ple_gguf, cfg)
    prof = _abs(cfg.expert_profile, cfg)
    mtp = _abs(cfg.mtp_dir, cfg)
    df2 = _abs(cfg.dflash2_pack, cfg)
    vision = _abs(cfg.vision_gguf, cfg)

    if pack:
        args.extend(["--pack", pack])
    if native:
        args.extend(["--native", native])
    if dense:
        args.extend(["--native-dense-gguf", dense])
    elif native:
        args.extend(["--native-dense-gguf", native])
    if embd:
        args.extend(["--embd-gguf", embd])
    if ple:
        args.extend(["--ple-gguf", ple])
    if prof:
        args.extend(["--expert-profile", prof])
    if vision:
        args.append("--vision")

    if cfg.expert_cache > 0:
        args.extend(["--expert-cache", str(cfg.expert_cache)])
    if cfg.resident_budget_gib > 0:
        args.extend(["--resident-budget-gib", f"{cfg.resident_budget_gib:g}"])
    if cfg.prefill > 0:
        args.extend(["--prefill", str(cfg.prefill)])

    args.extend(["--kv", cfg.kv_type])
    args.extend(["--max-context", str(cfg.max_context)])
    if cfg.kv_resident > 0:
        args.extend(["--kv-resident", str(cfg.kv_resident)])
    if cfg.kv_grow:
        args.append("--kv-grow")
    args.extend(["--vram-reserve-mib", str(cfg.vram_reserve_mib)])
    if cfg.ram_keep_gib > 0:
        args.extend(["--ram-keep-gib", f"{cfg.ram_keep_gib:g}"])
    if ple:
        args.extend(["--ple-io", cfg.ple_io])
    if cfg.pool_workers > 0:
        args.extend(["--pool-workers", str(cfg.pool_workers)])
    args.extend(["--prompt-cache", str(cfg.prompt_cache)])
    args.extend(["--conversation-cache-mib", str(cfg.conversation_cache_mib)])

    if cfg.use_dflash2 and df2:
        args.extend(
            [
                "--draft",
                "dflash2",
                "--draft-model",
                df2,
                "--draft-tap",
                (cfg.dflash2_tap or "block-input").strip(),
                "--draft-fallback",
                "none",
                "--draft-conf",
                f"{cfg.dflash2_conf:g}",
                "--spec",
                str(cfg.spec),
            ]
        )
        if not cfg.dflash2_native_head:
            sib = Path(df2).parent / "draft_vocab.bin"
            mtp_dv = Path(mtp) / "draft_vocab.bin" if mtp else None
            if sib.is_file():
                args.extend(["--mtp-draft-vocab", str(sib)])
            elif mtp_dv and mtp_dv.is_file():
                args.extend(["--mtp-draft-vocab", str(mtp_dv)])
    elif cfg.use_mtp and mtp:
        args.extend(
            [
                "--mtp",
                mtp,
                "--spec",
                str(cfg.spec),
                "--spec-min-p",
                f"{cfg.spec_min_p:g}",
            ]
        )
    elif cfg.spec >= 2:
        args.extend(["--spec", str(cfg.spec)])

    extra = parse_extra_args(cfg.extra_args)
    i = 0
    while i < len(extra):
        if extra[i] == "--mtp-draft-vocab" and i + 1 < len(extra):
            extra[i + 1] = _abs(extra[i + 1], cfg)
            i += 2
            continue
        i += 1
    args.extend(extra)
    return args


def build_serve_config(cfg: LaunchConfig, log_path: Path | None = None) -> dict[str, Any]:
    exe = resolve_engine_exe(cfg)
    tok = resolve_tokenizer_dir(cfg)
    env = parse_env_text(cfg.extra_env)
    if cfg.use_dflash2 and cfg.dflash2_native_head and "STRATA_DF2_HEAD" not in env:
        env["STRATA_DF2_HEAD"] = "native"
    model_id = cfg.model_id.strip() or "strata-local"
    display = cfg.model_name.strip() or model_id
    vision = _abs(cfg.vision_gguf, cfg)

    data: dict[str, Any] = {
        "exe": str(exe),
        "args": build_engine_args(cfg),
        "cwd": str(exe.parent),
        "tokenizer": tok,
        "model_name": model_id,
        "display_name": display,
        "env": env,
        "api_monitor": bool(cfg.api_monitor),
    }
    if log_path is not None:
        data["log"] = str(log_path)
    if vision:
        vision_exe = exe.parent / "strata-vision.exe"
        model_path = _abs(cfg.native_gguf, cfg)
        vis_cfg: dict[str, Any] = {
            "exe": str(vision_exe),
            "mmproj": vision,
            "model": model_path,
            "gpu": bool(cfg.vision_gpu),
        }
        if cfg.vision_max_tokens > 0:
            vis_cfg["max_tokens"] = int(cfg.vision_max_tokens)
        data["vision"] = vis_cfg
    if cfg.api_key.strip():
        data["api_key"] = cfg.api_key.strip()
    if cfg.any_model:
        data["any_model"] = True
    return data


def build_server_cli_args(cfg: LaunchConfig, config_path: Path) -> list[str]:
    args = [
        "--engine",
        "strata",
        "--config",
        str(config_path),
        "--host",
        cfg.host.strip() or "127.0.0.1",
        "--port",
        str(cfg.port),
    ]
    tok = resolve_tokenizer_dir(cfg)
    if tok:
        args.extend(["--tokenizer", tok])
    if cfg.api_key.strip():
        args.extend(["--api-key", cfg.api_key.strip()])
    if cfg.any_model:
        args.append("--any-model")
    if cfg.idle_unload_s > 0:
        args.extend(["--idle-unload", str(cfg.idle_unload_s)])
    if cfg.api_monitor:
        args.append("--api-monitor")
    if cfg.open_browser:
        args.append("--open")
    return args


def validate_config(cfg: LaunchConfig) -> list[str]:
    errors: list[str] = []
    exe = resolve_engine_exe(cfg)
    if not exe.is_file():
        errors.append(tr("err.engine_missing", exe=exe))
    if cfg.models_dir.strip() and not Path(cfg.models_dir.strip()).is_dir():
        errors.append(tr("err.models_missing", path=cfg.models_dir))
    pack = _abs(cfg.pack_dir, cfg)
    if not pack:
        errors.append(tr("err.pack_empty"))
    elif not Path(pack).is_dir():
        errors.append(tr("err.pack_missing", path=pack))
    tok = resolve_tokenizer_dir(cfg)
    if not tok or not Path(tok).is_dir():
        errors.append(tr("err.tokenizer_missing"))
    native = _abs(cfg.native_gguf, cfg)
    if native and not Path(native).is_file():
        errors.append(tr("err.native_missing", path=native))
    dense = _abs(cfg.dense_gguf, cfg)
    if dense and not Path(dense).is_file():
        errors.append(tr("err.dense_missing", path=dense))
    embd = resolve_effective_embd(cfg)
    if embd and not Path(embd).is_file():
        errors.append(tr("err.embd_missing", path=embd))
    ple = _abs(cfg.ple_gguf, cfg)
    if ple and not Path(ple).is_file():
        errors.append(tr("err.ple_missing", path=ple))
    mtp = _abs(cfg.mtp_dir, cfg)
    if cfg.use_mtp and not cfg.use_dflash2 and (not mtp or not Path(mtp).is_dir()):
        errors.append(tr("err.mtp_missing"))
    df2 = _abs(cfg.dflash2_pack, cfg)
    if cfg.use_dflash2:
        if not df2 or not Path(df2).is_file():
            errors.append(tr("err.df2_missing"))
        elif not cfg.dflash2_native_head:
            sib = Path(df2).parent / "draft_vocab.bin"
            mtp_dv = Path(mtp) / "draft_vocab.bin" if mtp else None
            if not sib.is_file() and not (mtp_dv and mtp_dv.is_file()):
                errors.append(tr("err.df2_vocab_missing"))
    prof = _abs(cfg.expert_profile, cfg)
    if prof and not Path(prof).is_file():
        errors.append(tr("err.profile_missing", path=prof))
    vision = _abs(cfg.vision_gguf, cfg)
    if vision:
        if not Path(vision).is_file():
            errors.append(tr("err.vision_missing", path=vision))
        if not (exe.parent / "strata-vision.exe").is_file():
            errors.append(tr("err.vision_exe_missing", path=exe.parent / "strata-vision.exe"))
        if not native:
            errors.append(tr("err.vision_needs_native"))
    if not (1 <= cfg.port <= 65535):
        errors.append(tr("err.port_range"))
    if cfg.host.strip() == "0.0.0.0" and not cfg.api_key.strip():
        errors.append(tr("err.public_no_key"))
    try:
        parse_env_text(cfg.extra_env)
    except ValueError as e:
        errors.append(str(e))
    try:
        parse_extra_args(cfg.extra_args)
    except ValueError as e:
        errors.append(tr("err.extra_args", err=e))
    return errors


def format_command_preview(cfg: LaunchConfig) -> str:
    exe = resolve_engine_exe(cfg)
    env = {}
    try:
        env = parse_env_text(cfg.extra_env)
    except ValueError:
        pass
    if cfg.use_dflash2 and cfg.dflash2_native_head and "STRATA_DF2_HEAD" not in env:
        env["STRATA_DF2_HEAD"] = "native"
    parts = [f"{k}={v}" for k, v in env.items()]
    line = " ".join(
        [f'"{exe}"'] + [f'"{a}"' if " " in a else a for a in build_engine_args(cfg)]
    )
    if parts:
        return "\n".join(parts) + "\n" + line
    return line


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def list_profiles() -> list[Path]:
    return sorted(profiles_dir().glob("*.json"), key=lambda p: p.name.lower())


def sanitize_filename(name: str) -> str:
    clean = "".join(c if c.isalnum() or c in "._- " else "_" for c in name).strip()
    return clean or "profile"


def save_profile(cfg: LaunchConfig) -> Path:
    name = sanitize_filename(cfg.profile_name)
    path = profiles_dir() / f"{name}.json"
    save_json(path, cfg.to_dict())
    return path


def _load_settings_blob() -> dict[str, Any]:
    sf = settings_file()
    if sf.is_file():
        try:
            data = load_json(sf)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_last_state(cfg: LaunchConfig) -> None:
    blob = _load_settings_blob()
    blob["last"] = cfg.to_dict()
    save_json(settings_file(), blob)


def load_last_state() -> LaunchConfig:
    blob = _load_settings_blob()
    if isinstance(blob.get("last"), dict):
        return LaunchConfig.from_dict(blob["last"])
    return LaunchConfig()


VALID_UI_THEMES = ("dark", "light", "magi", "eva01", "eva02", "minimal")
DEFAULT_UI_THEME = "minimal"
DEFAULT_UI_LANGUAGE = "en"


def load_ui_theme() -> str:
    blob = _load_settings_blob()
    ui = blob.get("ui")
    if isinstance(ui, dict) and ui.get("theme") in VALID_UI_THEMES:
        return str(ui["theme"])
    return DEFAULT_UI_THEME


def save_ui_theme(theme: str) -> None:
    clean = theme if theme in VALID_UI_THEMES else DEFAULT_UI_THEME
    blob = _load_settings_blob()
    ui = blob.get("ui") if isinstance(blob.get("ui"), dict) else {}
    ui["theme"] = clean
    blob["ui"] = ui
    save_json(settings_file(), blob)


def load_ui_language() -> str:
    blob = _load_settings_blob()
    ui = blob.get("ui")
    if isinstance(ui, dict) and ui.get("language") in VALID_UI_LANGUAGES:
        return str(ui["language"])
    return DEFAULT_UI_LANGUAGE


def save_ui_language(lang: str) -> None:
    clean = lang if lang in VALID_UI_LANGUAGES else DEFAULT_UI_LANGUAGE
    blob = _load_settings_blob()
    ui = blob.get("ui") if isinstance(blob.get("ui"), dict) else {}
    ui["language"] = clean
    blob["ui"] = ui
    save_json(settings_file(), blob)
