"""Recompute the five report tables using only the Python standard library."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GROUPS = ("helical", "gear", "bowl", "animals")
NAMES = ("Helical", "Gear", "Bowl", "Animal")
MODELS = ("A", "B", "C1", "C2")
FIELDS = ("overall", "uniform", "near", "inside")
PAIRS = (("C1", "B"), ("C2", "B"), ("C2", "C1"), ("C2", "A"))
OMISSIONS = ((), ("48417",), ("55559",), ("48417", "55559"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def load(inputs, published):
    shapes = json.loads((ROOT / "data/objects.json").read_text())
    ids = {s["object_id"]: s for s in shapes}
    require(len(ids) == len(shapes) == 12, "Expected twelve distinct objects")
    for group in GROUPS:
        require(sum(s["category"] == group for s in shapes) == 3, group)
    expected = {(obj, m) for obj in ids for m in MODELS}
    history = defaultdict(list)
    for r in read(inputs / "history.csv"):
        obj = r["object_id"]
        require(r["category"] == ids[obj]["category"], obj)
        history[obj, r["method"]].append(r)
    require(set(history) == expected, "Incomplete validation history")
    rows, counts, devices = {}, {}, {}
    for r in read(inputs / "errors.csv"):
        obj, m = key = (r["object_id"], r["method"])
        require(key in expected and key not in rows, f"Unknown or duplicate run {key}")
        require(r["category"] == ids[obj]["category"] and int(r["seed"]) == 41, key)
        require(r["device"] == devices.setdefault(obj, r["device"]), f"Mixed devices for {obj}")
        if published:
            require(ids[obj]["device"] == r["device"], key)
        if m in ("C1", "C2"):
            scale = float(r["distance_lambda"])
            require(math.isfinite(scale) and scale > 0, key)
        else:
            require(not r["distance_lambda"], key)
        series = history[key]
        require([int(v["step"]) for v in series] == [1, *range(1000, 20001, 1000)], key)
        require(all(0 <= float(v[k]) < math.inf for v in series for k in ("train_mse", "val_mse")), key)
        step = min(series, key=lambda v: float(v["val_mse"]))["step"]
        row = {k: r[k] for k in ("category", "object_id", "seed", "method", "device")}
        for field in FIELDS:
            n = int(r[field + "_n"])
            sse = float(r[field + "_sse"])
            require(0 < n <= 16384 and 0 <= sse < math.inf, key)
            require(counts.setdefault((obj, field), n) == n, f"Mismatched test counts {key}")
            require(n == {"overall": 16384, "uniform": 8192}.get(field, n), key)
            row[field] = sse / n
        rows[key] = dict(row, best_step=step, distance_lambda=r["distance_lambda"])
    require(set(rows) == expected, "Expected 48 complete runs")
    return ids, rows


def summarize(ids, rows):
    def category(c, m, k, omit=()):
        return mean(rows[i, m][k] for i in ids if ids[i]["category"] == c and i not in omit)

    def macro(m, k, omit=()):
        return mean(category(c, m, k, omit) for c in GROUPS)

    def reduction(m, ref, k, omit=()):
        return 100 * (1 - macro(m, k, omit) / macro(ref, k, omit))

    tables = {"by_seed": list(rows.values())}
    tables["by_object"] = [{k: r[k] for k in ("category", "object_id", "method", *FIELDS)}
                           for r in rows.values()]
    tables["by_class"] = [dict(category=c, method=m, **{k: category(c, m, k) for k in FIELDS})
                          for c in GROUPS for m in MODELS]
    tables["macro"] = [dict(method=m, **{k: macro(m, k) for k in FIELDS}) for m in MODELS]
    tables["comparisons"] = [
        dict(model=m, reference=ref, **{k + "_pct": reduction(m, ref, k) for k in FIELDS},
             **{k + "_paired_pct": mean(100 * (1 - rows[i, m][k] / rows[i, ref][k]) for i in ids)
                for k in ("overall", "near")}) for m, ref in PAIRS]
    tables["sensitivity"] = [
        dict(omitted=" and ".join(omit) or "None", **{m: macro(m, "near", omit) for m in MODELS},
             **{"vs_" + m + "_pct": reduction("C2", m, "near", omit) for m in ("C1", "A")})
        for omit in OMISSIONS]
    scales = {m: mean(float(rows[i, m]["distance_lambda"]) for i in ids) for m in ("C1", "C2")}
    return tables, scales


def tex_rows(ids, runs, tables):
    def num(x, bold=False):
        s = f"{x * 1e6:.4f}"
        return r"\textbf{" + s + "}" if bold else s

    def pct(x):
        return f"{x:.2f}" + r"\%"

    macro = tables["macro"]
    yield "main", [[r["method"], *[num(r[k], r[k] == min(x[k] for x in macro)) for k in FIELDS]]
                   for r in macro]
    yield "ablation", [[r["model"] + " vs. " + r["reference"], pct(r["overall_pct"]), pct(r["near_pct"])]
                       for r in tables["comparisons"]]
    categories, objects = [], []
    for c, label in zip(GROUPS, NAMES):
        values = [r["near"] for r in tables["by_class"] if r["category"] == c]
        categories.append([label, *[num(v, v == min(values)) for v in values]])
        for j, i in enumerate(i for i in ids if ids[i]["category"] == c):
            objects.append([label if j == 0 else "", i[:8],
                            *[num(runs[i, m][k]) for k in ("overall", "near") for m in MODELS]])
    yield "categories", categories
    yield "per-shape", objects
    yield "sensitivity", [[r["omitted"], *[num(r[m]) for m in MODELS],
                          pct(r["vs_C1_pct"]), pct(r["vs_A_pct"])] for r in tables["sensitivity"]]


def compare(tables, scales):
    for name, data in tables.items():
        saved = read(RESULTS / (name + ".csv"))
        require(len(data) == len(saved), name)
        for i, (row, expected) in enumerate(zip(data, saved)):
            require(row.keys() == expected.keys(), name)
            for k, v in row.items():
                eq = math.isclose(v, float(expected[k]), rel_tol=1e-11) if isinstance(v, float) else v == expected[k]
                require(eq, f"{name}.csv line {i + 2}, {k}: {v} vs {expected[k]}")
    saved = json.loads((RESULTS / "scales.json").read_text())
    for m in scales:
        require(math.isclose(scales[m], saved[m], rel_tol=1e-12), m)


def run(inputs, output=None, published=True):
    ids, rows = load(inputs, published)
    tables, scales = summarize(ids, rows)
    if published:
        compare(tables, scales)
    if output:
        (output / "tables").mkdir(parents=True, exist_ok=False)
        for name, data in tables.items():
            with (output / (name + ".csv")).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
        (output / "scales.json").write_text(json.dumps(scales, indent=2) + "\n")
    for name, cells in tex_rows(ids, rows, tables):
        original = (RESULTS / "tables" / (name + ".tex")).read_text(encoding="utf8")
        header, tail = original.split(r"\midrule", 1)
        body, footer = tail.split(r"\bottomrule", 1)
        lines = [" & ".join(row) + r" \\" for row in cells]
        if name == "per-shape":
            for pos in (9, 6, 3):
                lines.insert(pos, r"\addlinespace[2pt]")
        rendered = "\n".join(lines)
        if published:
            require(re.sub(r"\s+", "", rendered) == re.sub(r"\s+", "", body), name + ".tex differs")
        if output:
            content = header + "\\midrule\n" + rendered + "\n\\bottomrule" + footer
            (output / "tables" / (name + ".tex")).write_text(content, encoding="utf8")
    print("Checked 12 shapes, 48 fits, 192 MSEs and 5 LaTeX tables." if published
          else "Aggregated 48 new fits. These may differ from the archived runs.")
    for r in tables["macro"]:
        print(r["method"].ljust(3), " ".join(f"{r[k] * 1e6:8.4f}" for k in FIELDS))
    for r in tables["comparisons"]:
        print(f"{r['model']} vs {r['reference']}: overall {r['overall_pct']:.2f}%, near {r['near_pct']:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="Aggregate a new evaluation instead of checking published values")
    parser.add_argument("--output", type=Path, help="Write regenerated CSV and LaTeX tables to a new directory")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("--output must be a new directory")
    run(args.inputs or RESULTS, args.output, args.inputs is None)
