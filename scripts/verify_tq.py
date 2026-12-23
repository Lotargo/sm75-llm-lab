"""Audit the recorded Qwen3 results, including the strict Strata fixture scoring."""

import json
import sys
from pathlib import Path

from tq_sanity import fixtures, score


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(directory):
    cases = fixtures()
    assert len(cases) == 12
    for _, _, _, expected in cases:
        kind = expected["kind"]
        if kind == "tool_call":
            call = {k: expected[k] for k in ("name", "arguments")}
            good = "<tool_call>" + json.dumps(call) + "</tool_call>"
        elif kind == "json":
            good = json.dumps(expected["value"])
        else:
            good = expected["value"]
        assert score(good, expected, "stop")
        assert not score(good, expected, "length")
        assert not score("extra" + good, expected, "stop")
        assert not score("```json\n" + good + "\n```", expected, "stop")
    assert not score('{"x":true}', {"kind": "json", "value": {"x": 1}}, "stop")
    assert not score('{"x":2,"x":1}', {"kind": "json", "value": {"x": 1}}, "stop")
    if directory is None:
        print("12 fixtures and negative controls passed")
        return
    summary = {}
    for mode in ("cr", "tq"):
        report = read(directory / f"sanity-{mode}.json")
        assert report["mode"] == mode and len(report["cases"]) == 12
        summary[mode] = {k: 0 for k in "IRT"}
        for row, (name, digest, ids, expected) in zip(
            report["cases"], cases, strict=True
        ):
            assert (name, digest, len(ids)) == (
                row["id"],
                row["fixture_sha256"],
                row["input"],
            )
            assert score(row["text"], expected, row["finish"]) == row["ok"]
            summary[mode][name[0]] += int(row["ok"])
        assert sum(summary[mode].values()) == report["passed"]
    src = read(directory / "source-answer.json")
    i2 = next(r for r in read(directory / "sanity-cr.json")["cases"] if r["id"] == "I2")
    assert src["text"] == i2["text"] and src["fixture_sha256"] == i2["fixture_sha256"]
    assert (
        src["passes"] == 1
        and src["same_as_cr"]
        and len(src["greedy_tokens"]) == i2["output"]
    )
    identity = read(directory / "identity.json")
    assert len(identity) == 6
    for model, want in [("Qwen3-4B", True), ("Qwen3-4B-Instruct-2507", False)]:
        shards = [r for r in identity if r["name"] == model]
        assert sum(r["tensors"] for r in shards) == 398
        assert [s["match"] for r in shards for s in r["samples"]] == [want] * 9
    cv = read(directory / "tq-conversion.json")
    assert len({r["matrix"] for r in cv["layers"]}) == 108 and cv["verified"] == 794
    assert [r["k"] for r in cv["layers"]] == [6, 6, 7] * 36
    check = read(directory / "tq-check.json")
    assert len(check) == 9 and max(row["gemv_rel_l2"] for row in check) < 1e-5
    assert sum(row["exact_decoded_weights"] for row in check) == 9 * 2560 * 9728
    ref = read(directory / "quality.json")
    for mode in ["tq", "tqdown", "tqgate", "tqup", "tqpair"]:
        q = read(directory / f"quality-{mode}.json")
        assert q["token_ids"] == ref["token_ids"] and q["nll_ref"] == ref["nll_ref"]
    paired = read(directory / "tq-pairs.json")
    assert [b["mode"] for b in paired["blocks"]] == ["tq", "cr", "cr", "tq"]
    for b in paired["blocks"]:
        assert sorted((r["n"], r["sample"]) for r in b["samples"]) == [
            (n, j) for n in (512, 2048) for j in range(3)
        ]
    print(summary)
    print("verified conversion, CPU/GPU checks, quality, scoring and timings")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
