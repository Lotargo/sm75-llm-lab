"""Verify the greedy unquantized output on I2, using the CR reply as a speculative prefix."""

import json

import torch
from convert_cr import BASE, SRC
from quality import ref
from safetensors import safe_open
from tq_sanity import fixtures, score, tokenizer


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    tok = tokenizer()
    ident, digest, ids, expected = next(t for t in fixtures() if t[0] == "I2")
    old = json.loads((BASE / "work/sanity-cr.json").read_text(encoding="utf8"))
    case = next(r for r in old["cases"] if r["id"] == ident)
    assert case["fixture_sha256"] == digest
    proposal = tok.encode(case["text"]).ids
    assert len(proposal) == case["output"]
    result = []
    passes = 0
    while len(result) < 128:
        # Only accept a token if all earlier proposals match the FP32 greedy choices.
        passes += 1
        ctx = ids + result + proposal
        _, states = ref(ctx)
        y = states[len(ids) + len(result) - 1 :].cuda()
        with safe_open(SRC, framework="pt") as f:
            emb = f.get_tensor("model.embed_tokens.weight")
            logits = torch.cat(
                [
                    torch.nn.functional.linear(y, w.cuda().float()).cpu()
                    for w in emb.split(4096)
                ],
                -1,
            )
        assert torch.isfinite(logits).all()
        choices = logits.argmax(-1).tolist()
        print(passes, len(result), ascii(tok.decode(choices)), flush=True)
        for i, token in enumerate(choices):
            if token in (151643, 151645):
                text = tok.decode(result, skip_special_tokens=False)
                data = {
                    "case": ident,
                    "fixture_sha256": digest,
                    "passes": passes,
                    "greedy_tokens": result,
                    "eos": token,
                    "text": text,
                    "ok": score(text, expected, "stop"),
                    "same_as_cr": text == case["text"],
                }
                (BASE / "work/source-answer.json").write_text(
                    json.dumps(data, indent=2)
                )
                print(data, flush=True)
                return
            result.append(token)
            if i >= len(proposal) or token != proposal[i]:
                proposal = choices[i + 1 :]
                break
    raise RuntimeError("No EOS in 128 tokens")


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
