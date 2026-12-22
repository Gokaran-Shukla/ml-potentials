/* Runs Python (Pyodide + NumPy + the course's mlip library) in a Web Worker,
 * so a long or infinite loop never freezes the page and can be stopped. */
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.28.3/full/";
importScripts(PYODIDE + "pyodide.js");

let py = null;
const loaded = new Set(["numpy"]);
const ready = (async () => {
  py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage(["numpy"]);
  const base = new URL(".", self.location.href).href;
  for (const f of ["mlip.py", "harness.py"]) {
    const src = await (await fetch(base + f + "?v=" + (self.location.search.slice(3) || "1"))).text();
    py.FS.writeFile("/home/pyodide/" + f, src);
  }
  py.runPython("import sys; sys.path.insert(0, '/home/pyodide')");
})();

const FIG_CODE = `
import io as _io, base64 as _b64, sys as _sys
_imgs = []
if "matplotlib.pyplot" in _sys.modules:
    import matplotlib.pyplot as _plt
    for _n in _plt.get_fignums():
        _f = _plt.figure(_n); _buf = _io.BytesIO()
        _f.savefig(_buf, format="png", dpi=110, bbox_inches="tight")
        _imgs.append(_b64.b64encode(_buf.getvalue()).decode())
    _plt.close("all")
_imgs
`;

self.onmessage = async (ev) => {
  const { id, code, tests } = ev.data;
  const out = [];
  try {
    self.postMessage({ id, status: "loading" });
    await ready;
    const want = [];
    const all = code + "\n" + (tests || "");
    if (/^\s*(import|from)\s+[^\n]*\bscipy\b/m.test(all) && !loaded.has("scipy")) want.push("scipy");
    if (/^\s*(import|from)\s+[^\n]*\bmatplotlib\b/m.test(all) && !loaded.has("matplotlib")) want.push("matplotlib");
    if (/^\s*(import|from)\s+[^\n]*\bnetworkx\b/m.test(all) && !loaded.has("networkx")) want.push("networkx");
    if (/^\s*(import|from)\s+[^\n]*\bsklearn\b/m.test(all) && !loaded.has("scikit-learn")) want.push("scikit-learn");
    if (want.length) { self.postMessage({ id, status: "packages", pkgs: want }); await py.loadPackage(want); want.forEach((p) => loaded.add(p)); }
    if (want.includes("matplotlib") || loaded.has("matplotlib")) py.runPython("import matplotlib; matplotlib.use('Agg')");
    py.setStdout({ batched: (s) => out.push(s) });
    py.setStderr({ batched: (s) => out.push(s) });
    self.postMessage({ id, status: "running" });
    // a fresh namespace for every run; the harness module is re-imported so its results start empty
    const ns = py.runPython("import importlib, harness; importlib.reload(harness); {'__name__': '__main__'}");
    let error = null, results = null;
    try {
      await py.runPythonAsync(code, { globals: ns });
    } catch (e) { error = cleanTrace(String(e.message || e)); }
    if (tests != null && !error) {
      try {
        await py.runPythonAsync("from harness import check, check_close, check_state, check_raises\n" + tests, { globals: ns });
      } catch (e) { error = "The tests stopped with an error (often a missing function, or one that crashes):\n" + cleanTrace(String(e.message || e)); }
    }
    if (tests != null) results = py.runPython("import harness, json; json.dumps(harness._results())");
    let imgs = [];
    try { imgs = py.runPython(FIG_CODE).toJs(); } catch (e) { /* no figures */ }
    ns.destroy && ns.destroy();
    self.postMessage({ id, status: "done", out: out.join("\n"), error, results: results ? JSON.parse(results) : null, imgs });
  } catch (e) {
    self.postMessage({ id, status: "done", out: out.join("\n"), error: "Could not start Python: " + (e.message || e), fatal: true });
  }
};

function cleanTrace(t) {
  // drop the Pyodide-internal frames, keep the user's lines
  const lines = t.split("\n").filter((l) => !/\/lib\/python3[\d.]*\/|_pyodide|pyodide\/|eval_code_async|run_async|coroutine/.test(l));
  return lines.join("\n").replace(/File "<exec>"/g, "Your code").trim();
}
