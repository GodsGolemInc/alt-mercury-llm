import ast
import json
import os
import sys
import trace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = ROOT / "tests" / "cases.py"
BUILD = ROOT / "build"

TARGET_MODULES = [
    "utils",
    "make_fim",
    "mix_datasets",
    "prepare_data",
    "collect_code",
    "train",
    "infer",
    "eval_fim",
    "web_server",
]


def load_tests():
    sys.path.insert(0, str(ROOT))
    mod = __import__("tests.cases", fromlist=["*"])
    tests = []
    for name in dir(mod):
        if name.startswith("test_"):
            fn = getattr(mod, name)
            if callable(fn):
                tests.append((name, fn))
    tests.sort()
    return tests


def parse_module(path: Path):
    return ast.parse(path.read_text(encoding="utf-8"))


def statement_lines(node: ast.AST):
    lines = set()
    for child in ast.walk(node):
        if isinstance(child, ast.FunctionDef):
            continue
        if isinstance(child, ast.stmt) and hasattr(child, "lineno"):
            lines.add(child.lineno)
    return lines


def parent_map(tree: ast.AST):
    parents = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    return parents


def function_defs(tree: ast.AST, module: str):
    funcs = {}
    parents = parent_map(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if node.name == "main":
                continue
            parent = parents.get(node)
            if isinstance(parent, ast.FunctionDef) and parent.name == "main":
                continue
            func_id = f"{module}:{node.name}"
            func_lines = statement_lines(node)
            funcs[func_id] = (func_lines, node)
    return funcs


def call_graph(tree: ast.AST, module: str, func_ids):
    graph = {fid: set() for fid in func_ids}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        caller_id = f"{module}:{node.name}"
        if caller_id not in graph:
            continue
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name):
                    callee = f"{module}:{child.func.id}"
                elif isinstance(child.func, ast.Attribute) and isinstance(child.func.value, ast.Name):
                    callee = f"{module}:{child.func.attr}"
                else:
                    continue
                if callee in graph:
                    graph[caller_id].add(callee)
    return graph


def build_metadata():
    meta = {}
    for name in TARGET_MODULES:
        path = SRC / f"{name}.py"
        tree = parse_module(path)
        func_map = function_defs(tree, name)
        lines = set().union(*(func_lines for func_lines, _ in func_map.values())) if func_map else set()
        graph = call_graph(tree, name, func_map.keys())
        line_to_func = {}
        func_to_lines = {}
        for func_id, (func_lines, _) in func_map.items():
            func_to_lines[func_id] = func_lines
            for line in func_lines:
                line_to_func[(str(path), line)] = func_id
        meta[name] = {
            "path": str(path),
            "lines": lines,
            "funcs": func_map,
            "graph": graph,
            "line_to_func": line_to_func,
            "func_to_lines": func_to_lines,
        }
    return meta


def run_test(fn, target_paths):
    tracer = trace.Trace(trace=False, count=True)
    tracer.runfunc(fn)
    results = tracer.results()
    executed = set()
    for (filename, lineno), count in results.counts.items():
        if filename in target_paths and count > 0:
            executed.add((filename, lineno))
    return executed


def reachable_funcs(graph, seeds):
    seen = set(seeds)
    stack = list(seeds)
    while stack:
        cur = stack.pop()
        for nxt in graph.get(cur, []):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def compute_should_lines(executed, meta):
    funcs = set()
    for info in meta.values():
        for line in executed:
            if line in info["line_to_func"]:
                funcs.add(info["line_to_func"][line])
    should_lines = set()
    for info in meta.values():
        reachable = reachable_funcs(info["graph"], {f for f in funcs if f in info["graph"]})
        for func_id in reachable:
            should_lines |= {(info["path"], line) for line in info["func_to_lines"][func_id]}
    return should_lines


def redundancy_ratio(sets):
    total = sum(len(s) for s in sets)
    union = len(set().union(*sets)) if sets else 0
    if total == 0:
        return 0.0
    return 1.0 - (union / total)


def average_jaccard(sets):
    if len(sets) < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a = sets[i]
            b = sets[j]
            union = len(a | b)
            score = 0.0 if union == 0 else len(a & b) / union
            total += score
            pairs += 1
    return total / pairs if pairs > 0 else 0.0


def unique_rate(sets):
    if not sets:
        return 0.0
    counts = {}
    for s in sets:
        for line in s:
            counts[line] = counts.get(line, 0) + 1
    total = len(set().union(*sets)) if sets else 0
    if total == 0:
        return 0.0
    unique = sum(1 for v in counts.values() if v == 1)
    return unique / total


def impact_distribution(test_lines):
    total = len(set().union(*test_lines.values())) if test_lines else 0
    impacts = []
    for name, lines in test_lines.items():
        impact = 0.0 if total == 0 else len(lines) / total
        impacts.append({"test": name, "impact": round(impact, 4), "lines": len(lines)})
    impacts.sort(key=lambda item: item["impact"], reverse=True)
    return impacts


def greedy_cover(target, test_lines):
    remaining = set(target)
    chosen = []
    used = set()
    while remaining:
        best = None
        best_gain = 0
        for name, lines in test_lines.items():
            if name in used:
                continue
            gain = len(remaining & lines)
            if gain > best_gain:
                best_gain = gain
                best = name
        if best is None:
            break
        used.add(best)
        chosen.append(best)
        remaining -= test_lines[best]
    return chosen


def main():
    BUILD.mkdir(exist_ok=True)
    meta = build_metadata()
    target_paths = {meta[name]["path"] for name in meta}
    tests = load_tests()

    test_exec = {}
    test_should = {}
    for name, fn in tests:
        executed = run_test(fn, target_paths)
        test_exec[name] = executed
        test_should[name] = compute_should_lines(executed, meta)

    # Baseline: cover all executable lines across target modules.
    target_lines = set()
    for info in meta.values():
        target_lines |= {(info["path"], line) for line in info["lines"]}

    baseline_tests = [name for name, _ in tests]
    baseline_exec = [test_exec[name] for name in baseline_tests]
    baseline_red = redundancy_ratio(baseline_exec)
    baseline_jaccard = average_jaccard(baseline_exec)
    baseline_unique = unique_rate(baseline_exec)
    baseline_covered = set().union(*baseline_exec) if baseline_exec else set()
    baseline_covered = baseline_covered & target_lines
    baseline_missing = sorted(target_lines - baseline_covered)

    # Tobari-style: cover union of "should" lines.
    should_target = set().union(*test_should.values()) if test_should else set()
    tobari_tests = greedy_cover(should_target, test_exec)
    tobari_exec = [test_exec[name] for name in tobari_tests]
    tobari_red = redundancy_ratio(tobari_exec)
    tobari_jaccard = average_jaccard(tobari_exec)
    tobari_unique = unique_rate(tobari_exec)
    tobari_covered = set().union(*tobari_exec) if tobari_exec else set()
    tobari_covered = tobari_covered & should_target

    report = {
        "target_modules": TARGET_MODULES,
        "baseline": {
            "tests": baseline_tests,
            "test_count": len(baseline_tests),
            "redundancy_ratio": round(baseline_red, 4),
            "avg_jaccard": round(baseline_jaccard, 4),
            "unique_rate": round(baseline_unique, 4),
            "coverage_target_lines": len(target_lines),
            "covered_lines": len(baseline_covered),
            "impact_distribution": impact_distribution({name: test_exec[name] for name in baseline_tests}),
        },
        "tobari": {
            "tests": tobari_tests,
            "test_count": len(tobari_tests),
            "redundancy_ratio": round(tobari_red, 4),
            "avg_jaccard": round(tobari_jaccard, 4),
            "unique_rate": round(tobari_unique, 4),
            "should_target_lines": len(should_target),
            "covered_lines": len(tobari_covered),
            "impact_distribution": impact_distribution({name: test_exec[name] for name in tobari_tests}),
        },
    }

    out_path = BUILD / "coverage_compare.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    missing_path = BUILD / "coverage_missing.json"
    missing = {
        "baseline_missing": baseline_missing,
        "baseline_missing_count": len(baseline_missing),
    }
    missing_path.write_text(json.dumps(missing, indent=2), encoding="utf-8")

    selected_path = BUILD / "selected_tests.json"
    selected = {
        "baseline": baseline_tests,
        "tobari": tobari_tests,
    }
    selected_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
