#!/usr/bin/env python3
"""Verify the course: every runnable Python block runs, every exercise solution passes its tests and every starter
fails them.

    python3 tools/build.py && python3 tools/check.py [module-prefix ...]
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
NODE = "/opt/node22/bin/node" if Path("/opt/node22/bin/node").exists() else "node"
only = sys.argv[1:]
want = lambda ident: not only or any(ident.startswith(o) for o in only)  # noqa: E731

RUNNER = r'''
import sys, json, io, contextlib
sys.path.insert(0, ASSETS)
import importlib, harness
importlib.reload(harness)
ns = {"__name__": "__main__"}
buf = io.StringIO()
err = None
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(CODE, "<code>", "exec"), ns)
        if TESTS is not None:
            exec(compile("from harness import check, check_close, check_state, check_raises\n" + TESTS, "<tests>", "exec"), ns)
except Exception as e:
    import traceback
    err = traceback.format_exc(limit=3)
print(json.dumps({"out": buf.getvalue()[-3000:], "err": err, "results": harness._results() if TESTS is not None else None}))
'''


def run_py(code: str, tests: str | None, timeout: int = 180) -> dict:
    prog = f"ASSETS={str(ASSETS)!r}\nCODE={code!r}\nTESTS={tests!r}\n" + RUNNER
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0")
        try:
            r = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True, timeout=timeout, cwd=td, env=env)
        except subprocess.TimeoutExpired:
            return {"err": f"timeout after {timeout}s", "results": None, "out": ""}
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"err": (r.stderr or r.stdout)[-2000:], "results": None, "out": ""}


def passed(r: dict) -> bool:
    return not r["err"] and bool(r["results"]) and all(x["ok"] for x in r["results"])


def code_blocks():
    for f in sorted((ROOT / "content").glob("[0-9][0-9]-*.md")):
        if not want(f.stem):
            continue
        text = f.read_text()
        # skip blocks inside :::exercise (they are checked as exercises)
        lines, i, depth_ex = text.splitlines(), 0, 0
        while i < len(lines):
            l = lines[i]
            if re.match(r"^:::exercise", l):
                depth_ex = 1
            elif depth_ex and l.strip() == ":::":
                depth_ex = 0
            m = re.match(r"^```python\s*(\w*)\s*$", l)
            if m:
                j = i + 1
                body = []
                while not lines[j].startswith("```"):
                    body.append(lines[j])
                    j += 1
                if not depth_ex and m.group(1) in ("", "error"):
                    yield f"{f.stem}:{i + 1}", "\n".join(body), m.group(1)
                i = j
            i += 1


def main() -> int:
    data = json.loads((ROOT / "tools" / "exercises.json").read_text())
    bad = 0
    n_blocks = n_ex = n_ch = 0
    for where, code, mode in code_blocks():
        n_blocks += 1
        r = run_py(code, None)
        if os.environ.get("SHOW"):
            print(f"----- {where}\n{r['out']}")
        ok = (r["err"] is None) if mode == "" else (r["err"] is not None)
        if not ok:
            bad += 1
            print(f"BLOCK FAIL {where}:\n{r['err'] or '(expected an error)'}")
    for e in data["exercises"]:
        if not want(e["id"]):
            continue
        n_ex += 1
        s, t = run_py(e["solution"], e["tests"]), run_py(e["starter"], e["tests"])
        if not passed(s):
            bad += 1
            fails = [x for x in (s["results"] or []) if not x["ok"]]
            print(f"EXERCISE FAIL {e['id']} solution: {s['err'] or fails}")
        if passed(t):
            bad += 1
            print(f"EXERCISE FAIL {e['id']}: the starter passes the tests")
        elif t["err"] and "SyntaxError" in (t["err"] or ""):
            bad += 1
            print(f"EXERCISE FAIL {e['id']}: the starter has a syntax error")
    print(f"checked {n_blocks} code blocks, {n_ex} exercises: {'ALL OK' if not bad else f'{bad} problem(s)'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
