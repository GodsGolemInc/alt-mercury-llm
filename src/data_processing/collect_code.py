import argparse
import os
from pathlib import Path


def iter_files(root, exts):
    for path in Path(root).rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in exts:
            yield path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Root directory to scan")
    ap.add_argument("--out", required=True, help="Output text file")
    ap.add_argument("--max-bytes", type=int, default=2_000_000, help="Max bytes per file")
    ap.add_argument("--exts", default=".py,.js,.ts,.rs,.go,.java,.cpp,.c,.rb,.php")
    args = ap.parse_args()

    exts = {e.strip().lower() for e in args.exts.split(",") if e.strip()}
    total = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for path in iter_files(args.root, exts):
            try:
                data = path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if len(data.encode("utf-8")) > args.max_bytes:
                continue
            f.write(data)
            f.write("\n")
            total += 1
    print("Collected files:", total)


if __name__ == "__main__":
    main()
