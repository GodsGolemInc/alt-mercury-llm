import argparse
import random


def make_samples(text, min_len, max_len, samples):
    out = []
    n = len(text)
    for _ in range(samples):
        if n < max_len:
            start = 0
        else:
            start = random.randint(0, n - max_len - 1)
        seg_len = random.randint(min_len, max_len)
        seg = text[start : start + seg_len]
        if len(seg) < min_len:
            continue
        # Split into prefix/middle/suffix
        a = random.randint(8, max(8, len(seg) // 3))
        b = random.randint(a + 8, max(a + 8, 2 * len(seg) // 3))
        prefix = seg[:a]
        middle = seg[a:b]
        suffix = seg[b:]
        out.append((prefix, middle, suffix))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-len", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--samples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    with open(args.input, "r", encoding="utf-8") as f:
        text = f.read()

    samples = make_samples(text, args.min_len, args.max_len, args.samples)
    with open(args.out, "w", encoding="utf-8") as f:
        for prefix, middle, suffix in samples:
            f.write(prefix.replace("\n", "\\n"))
            f.write("\t")
            f.write(middle.replace("\n", "\\n"))
            f.write("\t")
            f.write(suffix.replace("\n", "\\n"))
            f.write("\n")

    print("Wrote", len(samples), "samples to", args.out)


if __name__ == "__main__":
    main()
