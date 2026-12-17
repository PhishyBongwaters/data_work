#!/usr/bin/env python3
"""Grade vision tagging results against pool ground truth.

Usage: grade.py [--taxonomy taxonomy.json] truth.json results.jsonl [...]
Truth acts are filtered to the vision taxonomy (context/age tags
are not the vision model's job and do not count against it).
"""
import json
import os
import sys

def load_taxonomy(argv):
    if "--taxonomy" in argv:
        i = argv.index("--taxonomy")
        if i + 1 >= len(argv):
            raise SystemExit("usage: grade.py [--taxonomy PATH] "
                             "truth.json results.jsonl [...]")
        path = argv[i + 1]
        del argv[i:i + 2]
    else:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "taxonomy.json")
    with open(path) as f:
        return set(json.load(f)["tags"])


def load_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                print(f"skipping malformed line in {path}")
                continue
            if not isinstance(row, dict) or "id" not in row:
                print(f"skipping row without id in {path}")
                continue
            rows.append(row)
    return rows


def grade(truth, rows, taxonomy):
    by_id = {r["id"]: r for r in rows if isinstance(r, dict) and "id" in r}
    f1s, precisions, recalls, int_err, secs = [], [], [], [], []
    valid = 0
    lines = []
    for t in truth:
        want = {a for a in t["acts"] if a in taxonomy}
        row = by_id.get(t["id"])
        if not row or not row.get("result"):
            lines.append(f"{t['id']}: NO RESULT (want {sorted(want)})")
            f1s.append(0.0)
            precisions.append(0.0)
            recalls.append(0.0)
            continue
        valid += 1
        got = {a for a in row["result"].get("acts", []) if a in taxonomy}
        tp = len(want & got)
        p = tp / len(got) if got else 0.0
        r = tp / len(want) if want else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        if "seconds" in row:
            secs.append(row["seconds"])
        if row["result"].get("intensity") and t.get("intensity"):
            int_err.append(abs(row["result"]["intensity"]
                               - t["intensity"]))
        lines.append(
            f"{t['id']}: F1={f1:.2f} want={sorted(want)} "
            f"got={sorted(got)} int {t.get('intensity')}->"
            f"{row['result'].get('intensity')} "
            f"conf={row['result'].get('confidence')} "
            f"{row.get('seconds', 'NA')}s src={t.get('source','data')}")
    n = len(truth)
    if n == 0:
        print("no truth rows; nothing to grade")
        return
    print("\n".join(lines))
    print(f"\nclips={n} valid_json={valid}/{n} "
          f"macro_F1={sum(f1s)/n:.3f} "
          f"precision={sum(precisions)/n:.3f} "
          f"recall={sum(recalls)/n:.3f} "
          f"intensity_MAE={sum(int_err)/max(len(int_err),1):.2f} "
          f"mean_seconds={sum(secs)/max(len(secs),1):.1f}")


def main():
    taxonomy = load_taxonomy(sys.argv)
    with open(sys.argv[1]) as f:
        truth = json.load(f)
    for path in sys.argv[2:]:
        rows = load_rows(path)
        print(f"\n=== {path} "
              f"({rows[0].get('model', 'unknown') if rows else 'empty'}) ===")
        grade(truth, rows, taxonomy)


def selftest():
    import contextlib
    import io
    import tempfile

    def capture(fn, *a):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn(*a)
        return buf.getvalue()

    # empty truth does not crash
    assert "no truth rows" in capture(grade, [], [], {"a"})
    # missing seconds / intensity / source tolerated
    truth = [{"id": 1, "acts": ["a"]}]
    rows = [{"id": 1, "result": {"acts": ["a", "zzz"]}}]
    out = capture(grade, truth, rows, {"a", "b"})
    assert "F1=1.00" in out and "NA" in out and "zzz" not in out, out
    # load_rows skips malformed and id-less rows
    fd, p = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w") as f:
        f.write('{"result": {"acts": ["a"]}}\n')
        f.write("not json\n")
        f.write('{"id": 7, "result": {"acts": ["a"]}}\n')
    try:
        loaded = load_rows(p)
    finally:
        os.remove(p)
    assert [r["id"] for r in loaded] == [7], loaded
    # --taxonomy without a value is a usage error, not IndexError
    try:
        load_taxonomy(["grade.py", "--taxonomy"])
        raise AssertionError("expected SystemExit")
    except SystemExit:
        pass
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
