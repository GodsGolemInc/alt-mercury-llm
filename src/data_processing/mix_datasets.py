import argparse
import random


def load_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Base training text")
    ap.add_argument("--fim", required=True, help="FIM TSV text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fim-ratio", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)

    base_lines = load_lines(args.base)
    fim_lines = load_lines(args.fim)

    total = len(base_lines) + len(fim_lines)
    fim_target = int(total * args.fim_ratio)

    # Sample to match target ratio.
    base_keep = max(1, total - fim_target)
    fim_keep = max(1, fim_target)

    random.shuffle(base_lines)
    random.shuffle(fim_lines)

    mixed = base_lines[:base_keep] + fim_lines[:fim_keep]
    random.shuffle(mixed)

    with open(args.out, "w", encoding="utf-8") as f:
        for line in mixed:
            f.write(line if line.endswith("\n") else line + "\n")

    print("Wrote mixed dataset:", args.out)
    print("Base lines:", base_keep, "FIM lines:", fim_keep)


if __name__ == "__main__":
    main()
