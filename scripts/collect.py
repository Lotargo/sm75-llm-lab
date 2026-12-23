"""Package local measurements without host paths or model weights."""

import json
import re
import subprocess
import sys
from pathlib import Path
from statistics import median


def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
for f in ("cr-conversion", "quality", "check-cr"):
    save(
        out / (f + ".json"),
        json.loads(Path("work/" + f + ".json").read_text(encoding="utf8")),
    )
guard = Path("work/strata-check.log").read_text(encoding="utf8")
assert "architecture is 'qwen3'" in guard and "0 out of range" in guard
(out / "strata-check.txt").write_text(guard, encoding="utf8")
merged = []
for i, src in enumerate(map(Path, sys.argv[2:]), 1):
    dest = out / f"run{i}"
    dest.mkdir()

    for f in sorted(src.glob("[0-9]-*.json")):
        checks = f.with_suffix(".check.txt").read_text(encoding="utf8")
        assert checks.replace(" ", "") == "2,3,5,7,11,13,17,19"
        entry = json.loads(f.read_text(encoding="utf8"))
        assert len(entry["samples"]) == 8
        entry["check"] = checks
        lines = (
            f.with_suffix(".log")
            .read_text(encoding="utf8", errors="replace")
            .splitlines()
        )
        entry["gpu"] = [
            s
            for s in lines
            if re.search(
                "RTX 2070|offloaded 37/37|buffer size =|allocated_peak_MiB|control-looking token|flash_attn +|type q8_0",
                s,
            )
        ]
        assert any("RTX 2070" in s for s in entry["gpu"])
        if "-ll" in f.stem:
            assert any("offloaded 37/37" in s for s in entry["gpu"])
        save(dest / f.name, entry)
        merged.extend(r for r in entry["samples"] if r["sample"])
    assert len(list(dest.glob("[0-9]-*.json"))) == 4
    (dest / "gpu.csv").write_text((src / "gpu.csv").read_text().strip() + "\n")
    p = (src / "prompts.json").read_text()
    if (out / "prompts.json").exists():
        assert (out / "prompts.json").read_text() == p
    (out / "prompts.json").write_text(p)
    subprocess.run([sys.executable, "scripts/summarize.py", str(dest)], check=True)
combined = {}
for n in (512, 2048):
    by = {}
    for e in ("cr", "ll"):
        a = [s for s in merged if s["expected"] == n and s["engine"] == e]
        assert len(a) == 6 * (len(sys.argv) - 2)
        by[e] = {
            "count": len(a),
            "pp": median(n * 1000 / s["timings"]["prompt_ms"] for s in a),
            "decode": median(128000 / s["timings"]["predicted_ms"] for s in a),
            "wall": median(s["wall_s"] for s in a),
            "fastest": min(s["wall_s"] for s in a),
            "slowest": max(s["wall_s"] for s in a),
        }
    combined[n] = by
print(combined)
save(out / "combined.json", combined)
