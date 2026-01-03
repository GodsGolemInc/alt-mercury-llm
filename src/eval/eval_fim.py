import argparse
import json

import torch

from core.infer import diffuse_generate
from core.train import TinyDiffusionLM
from core.utils import load_json


def unescape(s):
    return s.replace("\\n", "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fim", required=True)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()

    vocab = load_json(args.vocab)
    with open(args.model.replace("model.pt", "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = TinyDiffusionLM(
        cfg["vocab_size"], cfg["model_dim"], cfg["layers"], cfg["heads"], cfg["seq_len"]
    )
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.to(device)
    model.eval()

    total = 0
    exact = 0
    char_acc = 0.0

    with open(args.fim, "r", encoding="utf-8") as f:
        for line in f:
            if total >= args.limit:
                break
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            prefix, middle, suffix = map(unescape, parts)
            max_target = cfg["seq_len"] - (len(prefix) + len(suffix) + 1)
            if max_target <= 0:
                continue
            if len(middle) > max_target:
                middle = middle[:max_target]
            out = diffuse_generate(
                model,
                vocab,
                "",
                target_len=len(middle),
                steps=args.steps,
                prefix=prefix,
                suffix=suffix,
            )
            # Extract generated middle from the output text.
            if out.startswith(prefix) and out.endswith(suffix):
                gen_middle = out[len(prefix) : len(out) - len(suffix)]
            else:
                gen_middle = out

            total += 1
            if gen_middle == middle:
                exact += 1
            # Char-level accuracy
            mlen = max(1, len(middle))
            match = sum(1 for a, b in zip(gen_middle, middle) if a == b)
            char_acc += match / mlen

    if total == 0:
        print("No samples evaluated.")
        return

    print(f"samples: {total}")
    print(f"exact_match: {exact / total:.3f}")
    print(f"char_accuracy: {char_acc / total:.3f}")


if __name__ == "__main__":
    main()
