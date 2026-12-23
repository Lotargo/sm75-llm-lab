"""Audit raw token and memory traces before comparing CR with the CUDA reference."""

import csv
import itertools
import json
from statistics import median

from compare_cr2507 import ROOT, TOK, WORK, digest, load, save, speed_prompt, tasks
from tq_sanity import score

DEST = ROOT / "results/cr2507"


def export_run(r, stem):
    trace = r.pop("memory")
    rows = trace["samples"]
    with (DEST / (stem + ".csv")).open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(trace["columns"])
        writer.writerows(rows)
    phases = sorted({row[1] for row in rows})
    assert len(rows) > 10 and "idle" in phases
    r["vram"] = {
        "base_device_mib": trace["baseline_mib"],
        "peak_device_mib": max(row[2] for row in rows),
        "peak_dedicated_mib": max(row[3] for row in rows),
        "idle_dedicated_mib": median(row[3] for row in rows if row[1] == "idle"),
        "interval_ms_median": round(
            1000 * median(b[0] - a[0] for a, b in itertools.pairwise(rows)), 1
        ),
        "phase_peak_dedicated_mib": {
            k: max(row[3] for row in rows if row[1] == k) for k in phases
        },
    }
    save(DEST / (stem + ".json"), r)
    return r["vram"]["peak_dedicated_mib"]


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    ref = load(ROOT / "results/2507/q2507-bf16-cases.json")
    fixtures = tasks()
    cases = []
    for engine, cache in [
        ("dense", "q8_0"),
        ("dense", "f16"),
        ("int8", "f16"),
        ("w4", "f16"),
    ]:
        stem = f"{engine}-quality-20480-{cache}-1"
        r = load(WORK / (stem + ".json"))
        samples = r["samples"]
        assert len(samples) == len(ref) == len(fixtures) == 12
        for row, (ident, sha, ids, expected), prev in zip(
            samples, fixtures, ref, strict=True
        ):
            assert row["id"] == prev["id"] == ident
            assert row["fixture_sha256"] == prev["sha256"] == sha
            assert row["input"] == len(ids) == prev["timings"]["prompt_n"]
            assert row["input_sha256"] == digest(ids)
            assert row["ok"] == score(row["text"], expected, row["finish"])
            if engine == "dense" and cache == "q8_0":
                assert row["ok"] and prev["ok"]
                msg = prev["message"]
                if ident[0] == "T":
                    (call,) = msg["tool_calls"]
                    fn = call["function"]
                    reftext = (
                        '<tool_call>\n{"name": "'
                        + fn["name"]
                        + '", "arguments": '
                        + fn["arguments"]
                        + "}\n</tool_call>"
                    )
                else:
                    reftext = msg["content"]
                assert reftext == row["text"], ident
        if not cases:
            baseline = samples
        peak = export_run(r, stem)
        cases.append(
            {
                "engine": engine,
                "cache": cache,
                "kv_device": r.get("kv_device", "cuda"),
                "peak_dedicated_mib": peak,
                "total": sum(x["ok"] for x in samples),
                "groups": {
                    k: sum(x["ok"] for x in samples if x["id"][0] == k) for k in "ITR"
                },
                "same_tokens": sum(
                    x["output_sha256"] == b["output_sha256"]
                    for x, b in zip(samples, baseline, strict=True)
                ),
                "failed": [x["id"] for x in samples if not x["ok"]],
                "wall_s": sum(x["wall_s"] for x in samples),
            }
        )
    stats = {}
    for engine, blocks in [("dense", [1, 6]), ("int8", [2, 5]), ("w4", [3, 4])]:
        allrows = []
        peaks = []
        for i in blocks:
            stem = f"{engine}-speed-2048-f16-{i}"
            r = load(WORK / (stem + ".json"))
            assert (
                r["cap"] == 2048
                and r["cache"] == "f16"
                and r.get("kv_device", "cuda") == "cuda"
            )
            assert len(r["samples"]) == 4
            for j, row in enumerate(r["samples"]):
                assert (
                    row["input_sha256"] == digest(speed_prompt(TOK, j))
                    and row["input"] == 512
                )
                assert row["output"] == (16 if j == 0 else 128)
            peaks.append(export_run(r, stem))
            allrows.extend(r["samples"][1:])
        if engine == "dense":
            control = allrows
        stats[engine] = {
            k: median(row[k] for row in allrows) for k in ["pp_tps", "tg_tps", "wall_s"]
        }
        stats[engine].update(
            peak_dedicated_mib=max(peaks),
            peaks=peaks,
            tg_range=[
                min(row["tg_tps"] for row in allrows),
                max(row["tg_tps"] for row in allrows),
            ],
            exact_vs_dense=sum(
                a["output_sha256"] == b["output_sha256"]
                for a, b in zip(allrows, control, strict=True)
            ),
            stable=sum(
                a["output_sha256"] == b["output_sha256"]
                for a, b in zip(allrows[:3], allrows[3:], strict=True)
            ),
        )
    for prefix in ["cr", "w4"]:
        obj = load(WORK.parent / f"2507-{prefix}-conversion.json")
        obj["source_shards"] = json.loads(obj["source_shards"])
        assert obj["verified_tensors"] == 902
        save(DEST / f"{prefix}-conversion.json", obj)
    save(DEST / "checks.json", load(WORK / "checks.json"))
    result = {"speed": stats, "quality": cases}
    save(DEST / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
