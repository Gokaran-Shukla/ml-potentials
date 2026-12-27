# ML Potentials Mastery

**An interactive course on machine-learning interatomic potentials: every method derived, built from scratch, and judged for 2D and 3D materials.**

**🌐 Website: <https://gokaran-shukla.github.io/ml-potentials/>**

From the Born–Oppenheimer surface to MACE, universal models and active learning. Each module derives the energy, the forces and the training equations step by step, runs them in the browser, tests them with quizzes and graded exercises, and says how the method behaves for bulk crystals and for layers.

## Built on twenty books

Every module ends with **Twenty books, one chapter**: what the books agree on about its topic, what each adds, and where they differ. The site's Book Map lists 57 chapters and links each to the sections that teach its main topics. The text, programs and exercises are original; nothing is copied from the books.

1. *Understanding Molecular Simulation: From Algorithms to Applications*, Daan Frenkel and Berend Smit (2nd ed., 2002)
2. *Computer Simulation of Liquids*, Michael P. Allen and Dominic J. Tildesley (2nd ed., 2017)
3. *Statistical Mechanics: Theory and Molecular Simulation*, Mark E. Tuckerman (2nd ed., 2023)
4. *Gaussian Processes for Machine Learning*, Carl Edward Rasmussen and Christopher K. I. Williams (2006)
5. *Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges*, Michael M. Bronstein, Joan Bruna, Taco Cohen and Petar Veličković (2021)
6. *Graph Representation Learning*, William L. Hamilton (2020)
7. *Deep Learning*, Ian Goodfellow, Yoshua Bengio and Aaron Courville (2016)
8. *Pattern Recognition and Machine Learning*, Christopher M. Bishop (2006)
9. *Deep Learning for Molecules & Materials*, Andrew D. White (online, 2022)
10. *Machine Learning Meets Quantum Physics*, Kristof T. Schütt, Stefan Chmiela, O. Anatole von Lilienfeld, Alexandre Tkatchenko, Koji Tsuda and Klaus-Robert Müller (editors) (2020)
11. *Quantum Chemistry in the Age of Machine Learning*, Pavlo O. Dral (editor) (2022)
12. *Density Functional Theory: A Practical Introduction*, David S. Sholl and Janice A. Steckel (1st ed., 2009)
13. *Electronic Structure: Basic Theory and Practical Methods*, Richard M. Martin (2nd ed., 2020)
14. *Ab Initio Molecular Dynamics: Theory and Implementation*, Dominik Marx and Jürg Hutter (2009)
15. *Interatomic Forces in Condensed Matter*, Mike Finnis (2003)
16. *Modeling Materials: Continuum, Atomistic and Multiscale Techniques*, Ellad B. Tadmor and Ronald E. Miller (2011)
17. *Introduction to Lattice Dynamics*, Martin T. Dove (1993)
18. *The Theory of Intermolecular Forces*, Anthony J. Stone (2nd ed., 2013)
19. *Group Theory in a Nutshell for Physicists*, A. Zee (2016)
20. *The Physics of Graphene*, Mikhail I. Katsnelson (2nd ed., 2020)

## At a glance

- **25 modules in 6 parts**, about 170 hours of study
- **2200 quiz questions: 100 in each of modules 01–22, plus shorter quizzes in 23–25** (161 multiple-answer, 847 calculations), each with an explanation
- **31 auto-graded Python exercises** with explained solutions
- **12 worked projects**, including a neural-network potential, a message-passing and an equivariant potential trained on forces, active learning, and a complete 2D capstone
- **18 interactive simulations** (live MD, Gaussian processes, flexural phonons, moiré cells, extrapolation grade, a potential picker, and more)
- **A searchable catalogue of 68 potentials and families** with their suitability for 2D and 3D
- Practical inputs for VASP, MACE, NequIP, DeePMD-kit, GPUMD, LAMMPS, phonopy and SLURM
- The library [`assets/mlip.py`](assets/mlip.py): neighbour lists, reference potentials, descriptors with exact gradients, SO(3) coupling, an automatic-differentiation engine, MD and phonons in one readable NumPy file

## Contents

### Part I · Foundations

1. The Potential Energy Surface: What an ML Potential Learns
2. Symmetry, Locality and Body Order
3. Fitting Energies, Forces and Stresses

### Part II · Descriptors, Kernels and Linear Models

4. Behler–Parrinello Networks and Symmetry Functions
5. Gaussian Approximation Potentials and SOAP
6. Kernel Force Fields: sGDML, FCHL and On-the-Fly Learning in VASP
7. Linear Potentials: SNAP, Moment Tensor Potentials and Ultra-Fast Splines
8. The Atomic Cluster Expansion
9. Deep Potential and Neuroevolution Potentials

### Part III · Graph and Equivariant Networks

10. Message Passing I: SchNet, DimeNet, M3GNet, CHGNet
11. Equivariance: Representations of SO(3) and O(3)
12. Equivariant Potentials: PaiNN, NequIP, SevenNet and Allegro
13. MACE: Higher Body Order in Few Layers
14. Transformers, SO(2) Tricks and Unconstrained Models
15. Universal Potentials, Benchmarks and Fine-Tuning

### Part IV · Beyond Short-Range Energies

16. Long-Range Interactions: Electrostatics and Dispersion
17. Spins, Fields and Electrons: Magnetic Potentials and ML Hamiltonians
18. Uncertainty and Active Learning

### Part V · Using Potentials in 2D and 3D

19. Molecular Dynamics and Statistical Mechanics with ML Potentials
20. Three-Dimensional Materials: From Equation of State to Thermal Conductivity
21. Two-Dimensional Materials: Bending, Ripples, Layers and Moiré
22. Practical Workflow and Capstone: From VASP Data to Production

### Part VI · Rare Events, Free Energies and Quantum Nuclei

23. Monte Carlo, Free Energies and Phase Boundaries
24. Rare Events: Barriers, Paths and Kinetic Monte Carlo
25. Quantum Nuclei: Path Integrals with Learned Potentials

## Study plans

| Plan | Modules |
|---|---|
| Full course | 01–25 in order |
| I need a potential this month | 01–03, 13, 15, 18, 22 |
| 2D materials | 01–03, 07, 09, 12, 13, 15, 16, 21, 22 |
| Theory of representations | 02, 04, 05, 07, 08, 10–14 |
| Magnetism and electronic structure | 01–03, 08, 11, 12, 16, 17 |

## Run it locally

```bash
pip install markdown pygments numpy scipy matplotlib
cd tools && npm install && cd ..     # KaTeX, used to render the mathematics at build time
python3 tools/build.py               # writes the website to docs/
python3 -m http.server -d docs 8000  # open http://localhost:8000
python3 tools/check.py               # runs every code block and checks every exercise
```

`python3 tools/check.py 12` checks a single module; `SHOW=1` prints the outputs. See [`tools/AUTHORING.md`](tools/AUTHORING.md) for the content format.

## Citing

Please cite the course using the metadata in [`CITATION.cff`](CITATION.cff).

## Licence

© 2026 Gokaran Shukla. Course text and figures: CC BY 4.0. Code: MIT. See [`LICENSE`](LICENSE).

## Author

**Gokaran Shukla**, computational condensed matter physicist ([website](https://gokaran-shukla.github.io), [Google Scholar](https://scholar.google.com/citations?user=ChR9ktYAAAAJ), [ORCID](https://orcid.org/0000-0001-9332-3332))
