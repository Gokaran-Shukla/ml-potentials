## How this course is organised

**25 modules in six parts** go from the Born–Oppenheimer equation to production simulations of bulk crystals and layers. Every module contains full derivations, code that runs in the page, exercises that are graded automatically, quizzes, a section on applicability in 2D and 3D, and challenge questions with answers. Nine modules end with a worked project.

| Part | Modules | What you will be able to do |
|---|---|---|
| I · Foundations | 01–03 | Derive the energy surface, forces and stress; state the symmetries; fit energies and forces; write a double backward pass |
| II · Descriptors, kernels and linear models | 04–09 | Build Behler–Parrinello networks, GAP, SNAP, MTP, ACE, DeePMD and NEP from their equations |
| III · Graph and equivariant networks | 10–15 | Build message-passing and equivariant networks, understand MACE and the current transformers, fine-tune universal models |
| IV · Beyond short-range energies | 16–18 | Add electrostatics, dispersion and spins; quantify uncertainty; run active learning |
| V · Using potentials in 2D and 3D | 19–22 | Run and check MD, compute phonons, elasticity and transport, treat bending and moiré, publish a validated potential |
| VI · Rare events, free energies and quantum nuclei | 23–25 | Compute free energies and phase boundaries, barriers and rates, and treat light nuclei as quantum particles |

## Prerequisites

Linear algebra, calculus, some Python and basic solid-state physics (lattices, phonons). Group theory is developed in Module 11. No previous machine learning is needed.

## Study plans

| Plan | Time | Route |
|---|---|---|
| **Full course** | about 170 h | 01–25 in order |
| **I need a potential this month** | 35 h | 01–03, 13, 15, 18, 22 |
| **2D materials** | 55 h | 01–03, 07, 09, 12, 13, 15, 16, 21, 22 |
| **Theory of representations** | 60 h | 02, 04, 05, 07, 08, 10–14 |
| **Magnetism and electronic structure** | 40 h | 01–03, 08, 11, 12, 16, 17 |

## Conventions

Energies in eV, lengths in Å, masses in amu, time in fs. $\mathbf r_{ij} = \mathbf r_j-\mathbf r_i$ points from the central atom to its neighbour. $\mathbf g_{ij} = \partial E/\partial\mathbf r_{ij}$. The reference energies in the exercises are transparent analytic models ("fake DFT": Stillinger–Weber silicon in 3D and `GrapheneToy` in 2D), so every result can be checked against the exact answer. The library [`mlip.py`](assets/mlip.py) needs only NumPy.
