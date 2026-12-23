"""Check paired workloads and write compact statistics. Use Python 3.12+."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

folder = Path(sys.argv[1])
rows = []
keys = (
    "block",
    "engine",
    "sample",
    "expected",
    "prompt_tps",
    "decode_tps",
    "wall_s",
    "prefill_ms",
    "decode_ms",
    "engine_decode_tps",
    "output_sha256",
)
for path in sorted(folder.glob("[0-9]*-*.json")):
    block = json.loads(path.read_text(encoding="utf8"))
    for r in block["samples"]:
        tm, u = r["timings"], r["usage"]
        assert tm["prompt_n"] == u["prompt_tokens"] == r["expected"]
        assert tm["predicted_n"] == u["completion_tokens"] == 128
        assert tm.get("cache_n", 0) == 0
        assert u.get("prompt_tokens_details", {}).get("cached_tokens", 0) == 0
        assert not tm.get("draft_n", 0)
        assert hashlib.sha256(r["text"].encode()).hexdigest() == r["output_sha256"]
        assert r["finish"] == "length", r
        if not r["sample"]:
            continue
        r.update(
            prompt_tps=tm["prompt_per_second"],
            # llama.cpp counts 127 intervals for a 128-token completion.
            # Use the same numerator for both engines and preserve their own rates.
            decode_tps=1000 * u["completion_tokens"] / tm["predicted_ms"],
            engine_decode_tps=tm["predicted_per_second"],
            prefill_ms=tm["prompt_ms"],
            decode_ms=tm["predicted_ms"],
        )
        rows.append(r)
assert rows
with (folder / "samples.csv").open("w", newline="", encoding="utf8") as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)


def summarize(values):
    return {
        k: round(fn(values), 4)
        for k, fn in [("median", median), ("min", min), ("max", max)]
    }


candidate = "cr" if any(r["engine"] == "cr" for r in rows) else "rs"
engines = [candidate, "ll"] + (["w4"] if any(r["engine"] == "w4" for r in rows) else [])
result = {}
for size in [512, 2048]:
    subset = [r for r in rows if r["expected"] == size]
    assert subset
    pairs = {}
    stats = {}
    for e in engines:
        runs = [r for r in subset if r["engine"] == e]
        assert runs
        pairs[e] = [(r["sample"], r["output_sha256"]) for r in runs]
        stats[e] = {
            "count": len(runs),
            **{k: summarize([r[k] for r in runs]) for k in keys[4:10]},
        }
    assert [a for a, _ in pairs[candidate]] == [a for a, _ in pairs["ll"]]
    stats["equal_output_pairs"] = sum(
        a == b for a, b in zip(pairs[candidate], pairs["ll"], strict=True)
    )
    stats[f"{candidate}_vs_ll_percent"] = {
        k: round(
            100 * (stats[candidate][k]["median"] / stats["ll"][k]["median"] - 1), 2
        )
        for k in ("prompt_tps", "decode_tps", "wall_s")
    }
    if "w4" in engines:
        assert [a for a, _ in pairs["w4"]] == [a for a, _ in pairs["ll"]]
        for other in ("ll", "cr"):
            stats[f"w4_vs_{other}_percent"] = {
                k: round(
                    100 * (stats["w4"][k]["median"] / stats[other][k]["median"] - 1), 2
                )
                for k in ("prompt_tps", "decode_tps", "wall_s")
            }
            stats[f"w4_vs_{other}_equal"] = sum(
                a == b for a, b in zip(pairs["w4"], pairs[other], strict=True)
            )
    result[size] = stats
    print(size, stats["equal_output_pairs"], "matching pairs")
    for e in engines:
        print(e, *(stats[e][k]["median"] for k in keys[4:10]))
    print(stats[f"{candidate}_vs_ll_percent"])
(folder / "summary.json").write_text(
    json.dumps(result, indent=2) + "\n", encoding="utf8"
)
