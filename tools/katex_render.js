// Batch KaTeX rendering: reads [{t: tex, d: displayMode}] on stdin, prints [html|{err}] as JSON.
const katex = require("./node_modules/katex");
const MACROS = {
  "\\ket": "\\left|#1\\right\\rangle", "\\bra": "\\left\\langle #1\\right|", "\\braket": "\\left\\langle #1\\middle|#2\\right\\rangle",
  "\\ketbra": "\\left|#1\\middle\\rangle\\!\\middle\\langle #2\\right|", "\\expval": "\\left\\langle #1\\right\\rangle",
  "\\Tr": "\\operatorname{Tr}", "\\tr": "\\operatorname{tr}", "\\abs": "\\left|#1\\right|", "\\norm": "\\left\\lVert #1\\right\\rVert",
  "\\C": "\\mathbb{C}", "\\R": "\\mathbb{R}", "\\Z": "\\mathbb{Z}", "\\N": "\\mathbb{N}", "\\dg": "^{\\dagger}",
  "\\BQP": "\\mathsf{BQP}", "\\BPP": "\\mathsf{BPP}", "\\NP": "\\mathsf{NP}", "\\PP": "\\mathsf{P}", "\\QMA": "\\mathsf{QMA}", "\\PSPACE": "\\mathsf{PSPACE}",
  "\\poly": "\\operatorname{poly}", "\\sgn": "\\operatorname{sgn}", "\\diag": "\\operatorname{diag}", "\\span": "\\operatorname{span}", "\\rank": "\\operatorname{rank}",
};
const items = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = items.map(({ t, d }) => {
  try { return katex.renderToString(t, { displayMode: d, throwOnError: true, macros: { ...MACROS }, strict: "ignore" }); }
  catch (e) { return { err: String(e.message || e) }; }
});
process.stdout.write(JSON.stringify(out));
