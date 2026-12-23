"""Run a single local user prompt without starting a server."""

import argparse

import torch
from qwen_cr import Qwen, encode, tokenizer

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("message")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--w4a4", action="store_true")
    group.add_argument("--tq", action="store_true")
    cli.add_argument("--max-tokens", type=int, default=128)
    args = cli.parse_args()
    tok = tokenizer()
    ids = encode(tok, args.message)
    if not 1 <= args.max_tokens <= 2560 - len(ids):
        cli.error("Input and output together must fit in 2560 tokens.")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        from convert_tq import FF

        model = Qwen(w4a4=args.w4a4, tq=FF if args.tq else None)
        model.graph()
        output, _, _ = model.generate(ids, args.max_tokens)
        print(tok.decode(output, skip_special_tokens=True))
