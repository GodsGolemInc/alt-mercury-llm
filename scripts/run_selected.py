import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load_tests():
    sys.path.insert(0, str(ROOT))
    mod = __import__("tests.cases", fromlist=["*"])
    tests = {}
    for name in dir(mod):
        if name.startswith("test_"):
            fn = getattr(mod, name)
            if callable(fn):
                tests[name] = fn
    return tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="Path to selected_tests.json")
    ap.add_argument("--mode", choices=["baseline", "tobari"], default="tobari")
    args = ap.parse_args()

    data = Path(args.list).read_text(encoding="utf-8")
    selected = __import__("json").loads(data).get(args.mode, [])
    tests = load_tests()

    missing = [name for name in selected if name not in tests]
    if missing:
        print("Missing tests:", ", ".join(missing))
        sys.exit(1)

    for name in selected:
        tests[name]()
    print(f"Executed {len(selected)} tests ({args.mode})")


if __name__ == "__main__":
    main()
