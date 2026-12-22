# Authoring guide

Each module is `content/NN-slug.md` with front matter (`title`, `part`, `focus`, `time`, `summary`; the summary's
text after " Project - " is dropped from the home-page card).

## Module structure

1. Introduction paragraph.
2. Numbered sections `## N.k Title`, each followed by quizzes, widgets and exercises.
3. `## Challenge questions` with `:::answer` blocks.
4. `## Plan your project: …` — brief, "Plan before you code", milestones, then `:::answer Full solution with line-by-line explanation`
   containing one runnable ```python block followed by a line-by-line walkthrough.
5. `## The research frontier` and a **Read next** paragraph.

## Blocks

| Block | Syntax |
|---|---|
| Quiz | `:::quiz single` / `:::quiz multi`, options `- [x]` / `- [ ]`, explanation lines starting with `>` (required) |
| Exercise | `:::exercise Title`, prompt, then ```python starter / solution / tests, then the walkthrough |
| Widget | `:::widget name args` — functions in `assets/widgets.js` |
| Notes | `:::note`, `:::warn`, `:::deep`, `:::tip` with an optional title |

Math: `$…$` and `$$…$$` (KaTeX, rendered at build time; macros `\ket \bra \braket \expval \Tr \R \C …` in `tools/katex_render.js`).
Write literal dollars as `\$`.

## Conventions

* Energies in eV, lengths in Å, masses in amu. `r_ij = r_j - r_i`; `g_ij = dE/dr_ij`.
* Every module has an "Applicability in 2D and 3D" section and a "Review quiz".
* Tests use `check`, `check_close`, `check_raises` from `assets/harness.py`.
* Every Python block that is not `norun` must run in CPython with NumPy/SciPy/Matplotlib and `assets/mlip.py`.
* The catalogue data are in `assets/catalogue.js`.

## Question bank

`content/bank/NN.txt` holds the written questions, one per line: `S` or `M`, the question, the options (right ones start with `*`), and `>explanation`,
separated by `;;`. `tools/bank.py` adds calculation questions with computed answers until the module has 100, and checks for repeats.

## Verify

```bash
python3 tools/build.py            # builds docs/
python3 tools/check.py [prefix]   # runs blocks and exercises (solution passes, starter fails)
SHOW=1 python3 tools/check.py 07  # also prints block outputs
python3 tools/shot_widgets.py http://localhost:8000/modules/07-....html   # screenshots every widget, reports JS errors
```

Live self-test after deployment: `selftest.html?only=07` runs every exercise in the browser's Pyodide.
