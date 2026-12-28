"""Live telemetry snapshot collector for Strata Studio.

Polls Strata's built-in /metrics and /api/expert-heat JSON endpoints in a background
thread (with optional Bearer auth) and provides a lightweight local hardware fallback
via psutil + nvidia-smi when the inference server is stopped.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

import psutil


def _http_get_json(url: str, api_key: str = "", timeout: float = 1.2) -> dict[str, Any] | None:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def probe_local_hardware() -> dict[str, Any]:
    """Read local CPU, RAM, and NVIDIA GPU telemetry without blocking the UI."""
    vm = psutil.virtual_memory()
    cpu_pct = psutil.cpu_percent(interval=None)
    hw: dict[str, Any] = {
        "ram_used": int(vm.used),
        "ram_total": int(vm.total),
        "ram_pct": float(vm.percent),
        "cpu_pct": float(cpu_pct),
        "cpu_cores": psutil.cpu_count(logical=False) or 0,
        "cpu_threads": psutil.cpu_count(logical=True) or 0,
        "gpus": [],
    }
    try:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            creationflags=flags,
        ).decode("utf-8", errors="replace")
        for idx, line in enumerate(out.strip().splitlines()):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue

            def _flt(val: str) -> float | None:
                try:
                    return float(val)
                except Exception:
                    return None

            hw["gpus"].append(
                {
                    "index": idx,
                    "name": parts[0],
                    "mem_used_mib": _flt(parts[1]),
                    "mem_total_mib": _flt(parts[2]),
                    "util_pct": _flt(parts[3]),
                    "temp_c": _flt(parts[4]),
                    "power_w": _flt(parts[5]) if len(parts) > 5 else None,
                    "power_limit_w": _flt(parts[6]) if len(parts) > 6 else None,
                }
            )
    except Exception:
        pass
    return hw


def fetch_server_snapshot(
    base_url: str,
    api_key: str = "",
    include_expert_heat: bool = False,
    include_local_hw: bool = True,
) -> dict[str, Any]:
    """Collect one unified telemetry snapshot from Strata server + local hardware."""
    base = base_url.rstrip("/")
    metrics = _http_get_json(f"{base}/metrics", api_key=api_key, timeout=1.1)
    expert_heat = None
    if include_expert_heat and metrics is not None:
        expert_heat = _http_get_json(f"{base}/api/expert-heat", api_key=api_key, timeout=1.2)
    local_hw = probe_local_hardware() if include_local_hw else None
    return {
        "ok": metrics is not None,
        "ts": time.time(),
        "metrics": metrics,
        "expert_heat": expert_heat,
        "local_hw": local_hw,
    }


def build_expert_hex_grid(
    expert_heat: dict[str, Any] | None,
    *,
    vram_ratio: float | None = None,
    is_active: bool = False,
    activity_level: float = 0.0,
    cols: int = 18,
    rows: int = 8,
    pulse_phase: float = 0.0,
) -> tuple[list[int], list[float], list[str], int]:
    """Map Strata /api/expert-heat STRP rank data into Basalt's hex cluster grid.

    Returns (tiers, heats, tooltips, experts_per_cell).
    """
    n_cells = cols * rows
    tiers: list[int] = []
    heats: list[float] = []
    tips: list[str] = []

    if (
        isinstance(expert_heat, dict)
        and isinstance(expert_heat.get("rank"), list)
        and int(expert_heat.get("layers") or 0) > 0
        and int(expert_heat.get("experts") or 0) > 0
    ):
        layers = int(expert_heat["layers"])
        experts = int(expert_heat["experts"])
        ranks: list[int] = expert_heat["rank"]
        ranked = max(1, int(expert_heat.get("ranked") or 1))
        total_pairs = layers * experts
        per_cell = max(1, int(math.ceil(total_pairs / n_cells)))
        vr = max(0.0, min(1.0, vram_ratio if vram_ratio is not None else (ranked / max(1, total_pairs))))
        vram_rank_cut = int(round(ranked * vr))

        for cell in range(n_cells):
            start = cell * per_cell
            end = min(total_pairs, start + per_cell)
            if start >= total_pairs:
                tiers.append(2)
                heats.append(0.0)
                tips.append("")
                continue
            slice_ranks = [r for r in ranks[start:end] if r >= 0]
            l0, e0 = divmod(start, experts)
            l1, e1 = divmod(max(start, end - 1), experts)
            if not slice_ranks:
                tiers.append(2)
                heats.append(0.0)
                tips.append(f"L{l0}..L{l1} · E{e0}..E{e1} · CPU/RAM")
                continue

            best_rank = min(slice_ranks)
            in_vram = sum(1 for r in slice_ranks if r < vram_rank_cut)
            vram_frac = in_vram / max(1, end - start)
            tier = 0 if vram_frac >= 0.45 else 2

            # Heat intensity based on rank hotness (top-ranked experts glow hottest)
            rank_score = max(0.0, 1.0 - (best_rank / max(1.0, float(ranked))))
            if is_active:
                mod = 0.82 + 0.18 * math.sin(pulse_phase * 1.9 + cell * 0.73)
                heat = max(0.0, min(1.0, (rank_score ** 1.35) * (0.45 + 0.55 * activity_level) * mod))
            else:
                heat = max(0.0, min(0.82, (rank_score ** 1.7) * 0.62)) if rank_score > 0.28 else 0.0

            tiers.append(tier)
            heats.append(heat)
            loc = "VRAM" if tier == 0 else "RAM"
            tips.append(
                f"L{l0}-L{l1} · E{e0}-E{e1} ({end - start} exp) · {loc} · top rank #{best_rank + 1}"
            )
        return tiers, heats, tips, per_cell

    # Fallback deterministic expert residency map when STRP profile is not yet saved
    vr = max(0.0, min(1.0, vram_ratio if vram_ratio is not None else 0.0))
    vram_cells = int(round(n_cells * vr))
    for i in range(n_cells):
        # Deterministic spatial hash so hot clusters look organic and structured, never noisy random
        h_val = ((i * 2654435761) & 0xFFFFFFFF) / float(0xFFFFFFFF)
        tier = 0 if i < vram_cells else 2
        if is_active and tier == 0:
            wave = 0.5 + 0.5 * math.sin(pulse_phase * 2.1 + h_val * 6.283)
            heat = max(0.0, min(1.0, (h_val ** 1.6) * (0.35 + 0.65 * activity_level) * (0.65 + 0.35 * wave)))
        elif vr > 0.0 and tier == 0 and h_val > 0.78:
            heat = (h_val - 0.75) * 1.1
        else:
            heat = 0.0
        tiers.append(tier)
        heats.append(heat)
        tips.append(f"Cluster #{i + 1} · {'VRAM' if tier == 0 else 'CPU/RAM'}")
    return tiers, heats, tips, 16
