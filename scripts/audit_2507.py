"""Audit downloaded weights, GGUF tensor layouts and reproducible test evidence."""

import hashlib
import json
from collections import Counter
from statistics import median

from gyro_2507 import BASE, DENSE, OUT, PART, PREFIX, SRC, Header, jobs, signs

WORK = BASE / "work"
RESULT = BASE / "results/2507"
RESULT.mkdir(parents=True, exist_ok=True)


def read(name):
    return json.loads((WORK / name).read_text(encoding="utf-8-sig"))


def save(name, data):
    (RESULT / name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def inspect_model(path, tq=False):
    model = Header(path)
    assert model.fields["general.architecture"].contents() == "qwen3"
    assert model.fields["qwen3.rope.freq_base"].contents() == 5000000
    assert model.fields["qwen3.block_count"].contents() == 36
    types = {f.name: int(f.parts[4][0]) for f in model.info}
    assert len(types) == 398
    ffn = {name: k for name, k, _, _ in jobs()}
    for name, t in types.items():
        if name in ffn and tq:
            expected = 139 + ffn[name]
        elif name == "token_embd.weight":
            expected = 14
        elif "norm.weight" in name:
            expected = 0
        elif "ffn_down" in name:
            expected = 8
        else:
            expected = 13
        assert t == expected, (name, t, expected)
    if tq:
        assert model.fields["agention.trellis.state_bits"].contents() == 15
        assert set(model.fields[PREFIX + "weight_names"].contents()) == set(ffn)
        assert model.fields[PREFIX + "sign_widths"].contents() == list(signs())
        assert model.fields[PREFIX + "sign_values"].contents() == [
            int(x) for v in signs().values() for x in v
        ]
        with path.open("rb") as file:
            for f in model.info:
                if f.name not in ffn:
                    continue
                file.seek(model.base + int(f.parts[5][0]))
                data = (PART / (f.name + ".bin")).read_bytes()
                assert file.read(len(data)) == data, f.name
    typenames = {0: "F32", 8: "Q8_0", 13: "Q5_K", 14: "Q6_K", 145: "TQK6", 146: "TQK7"}
    return dict(Counter(typenames[t] for t in types.values()))


def run():
    report = {}
    hashes = []
    for path in [*sorted(SRC.glob("*.safetensors")), WORK / "2507-bf16.gguf", DENSE]:
        with path.open("rb") as file:
            hashes.append(
                {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": hashlib.file_digest(file, "sha256").hexdigest(),
                }
            )
    hf = {f["path"]: f for f in read(SRC / "manifest.json")}
    shards = set(read(SRC / "model.safetensors.index.json")["weight_map"].values())
    assert len(shards) == 3
    for name in shards:
        (entry,) = [f for f in hashes if f["file"] == name]
        assert (
            entry["sha256"] == hf[name]["lfs"]["oid"]
            and entry["bytes"] == hf[name]["size"]
        )
    report["dense"] = inspect_model(DENSE)
    if OUT.exists():
        report["tq67"] = inspect_model(OUT, True)
        with OUT.open("rb") as file:
            hashes.append(
                {
                    "file": OUT.name,
                    "bytes": OUT.stat().st_size,
                    "sha256": hashlib.file_digest(file, "sha256").hexdigest(),
                }
            )
        log = WORK / "2507-tq.log"
        rows = log.read_text(encoding="utf8").splitlines() if log.exists() else []
        sq = [r.split() for r in rows if r and r.split()[0].isdigit()]
        if len(sq) == 108:
            report["max_abs_decoder_delta_64_blocks_per_matrix"] = max(
                float(r[3]) for r in sq
            )
            report["encoding_seconds"] = float(sq[-1][-1])
    report["files"] = hashes
    save("weights.json", report)
    return report


def summarize(report):
    base = read("q2507-bf16-cases.json")

    def reply(r):
        m = r["message"]
        return m.get("content"), [t["function"] for t in m.get("tool_calls", [])]

    for name in [
        "gemma31",
        "q2507-bf16",
        "q2507-dense",
        "q2507-dense-vk",
        "q2507-tq67-vk",
    ]:
        if not (WORK / (name + "-cases.json")).exists():
            continue
        cases = read(name + "-cases.json")
        rows = [c for c in cases if c["id"] != "vision"]
        assert [(r["id"], r["sha256"]) for r in rows] == [
            (r["id"], r["sha256"]) for r in base
        ]
        save(name + "-cases.json", cases)
        score = {k: sum(c["ok"] for c in rows if c["id"].startswith(k)) for k in "ITR"}
        score["total"] = sum(score.values())
        score["same_answers_as_bf16"] = sum(
            reply(a) == reply(b) for a, b in zip(rows, base, strict=True)
        )
        score["failed"] = [c["id"] for c in rows if not c["ok"]]
        if name == "gemma31":
            score["vision"] = cases[0]["ok"]
        file = name + "-speed.json"
        if (WORK / file).exists():
            series = read(file)
            save(file, series)
            tests = [r["timings"] for r in series if not r["warmup"]]
            assert len(tests) == 3 and all(
                t["prompt_n"] == 512 and t["predicted_n"] == 128 and t["cache_n"] == 0
                for t in tests
            )
            score.update(
                {
                    k: median(t[k] for t in tests)
                    for k in ["prompt_per_second", "predicted_per_second"]
                }
            )
            score["exact_128_vs_bf16"] = sum(
                r["content"] == b["content"]
                for r, b in zip(
                    series[1:], read("q2507-bf16-speed.json")[1:], strict=True
                )
            )
        report[name] = score
        print(name, score, flush=True)
    save("ref-check.json", read("ref-check.json"))
    save("audit.json", report)


if __name__ == "__main__":
    summarize(run())
