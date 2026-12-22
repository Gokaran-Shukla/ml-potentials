# Catalogue of machine-learning potentials

<p class="lede">The published families of machine-learning interatomic potentials, and the classical ones they replaced, in one searchable table. Every entry links to the module that derives the method.</p>

The columns **3D** and **2D** rate suitability from one to three dots: limited, good, excellent. They are an editorial judgement, based on published applications, locality, smoothness and training data, not a benchmark score. "Local" means that atoms influence each other only within one cutoff; "semi-local" means message passing over several cutoffs.

<div id="catalogue"><p class="muted">Loading the catalogue…</p></div>

## How the families are related

| Step | What changed | Representative | Derived in |
|---|---|---|---|
| 1 | Fixed formulas | EAM, Tersoff | Module 01 |
| 2 | Hand-made invariants into a network | Behler–Parrinello | Module 04 |
| 3 | Invariants into a kernel | GAP | Module 05 |
| 4 | Systematic linear bases | SNAP, MTP, ACE | Modules 07–08 |
| 5 | Learned radial functions, hardware speed | DeePMD, NEP | Module 09 |
| 6 | Learned descriptors on graphs | SchNet, M3GNet | Module 10 |
| 7 | Features that rotate | NequIP, Allegro | Modules 11–12 |
| 8 | Many-body messages | MACE, GRACE | Modules 13–14 |
| 9 | Large equivariant or unconstrained transformers | eSEN, UMA, ORB, PET | Module 14 |
| 10 | One model for all elements | MACE-MP, MatterSim, NEP89 | Module 15 |
| 11 | More inputs: charge, spin, field | 4G-HDNNP, LES, mMTP | Modules 16–17 |

## Is one of these enough for my problem?

:::widget picker
:::

New models appear every month. For current rankings of universal models see the [Matbench Discovery leaderboard](https://matbench-discovery.materialsproject.org).
