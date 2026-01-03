import argparse
import os

from core.utils import build_char_vocab, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        text = f.read()

    os.makedirs(args.out, exist_ok=True)

    vocab = build_char_vocab(text)
    save_json(os.path.join(args.out, "vocab.json"), vocab)

    # Keep the raw text; training will slice into fixed-length sequences.
    with open(os.path.join(args.out, "train.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    print("Wrote vocab and train.txt to", args.out)


if __name__ == "__main__":
    main()
