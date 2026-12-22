---
title: "Practical Workflow and Capstone: From VASP Data to Production"
part: Part V · Using Potentials in 2D and 3D
focus: ★★★ Essential
time: 9 h
summary: How to choose, train, validate and publish a potential. A decision procedure, cost estimates, dataset scripts, SLURM job files for fine-tuning and training, LAMMPS and phonopy inputs, a validation checklist, and reporting standards. Capstone - a complete potential for a honeycomb monolayer from data generation to finite-temperature properties, all in one script.
---

This module turns the course into a procedure.

## 22.1 Choosing a potential

:::widget picker
:::

Ask in this order:

1. **Is the physics in the inputs?** Spins, charges, fields: Modules 16 and 17.
2. **Is a universal model already good enough?** Test before you train.
3. **How many atoms and steps?** This fixes the cost per atom.
4. **How many DFT calculations can you afford?**
5. **How many elements?**

**Cost estimate.** Wall time $= N_{atoms}\times N_{steps}\times t_{atom}$. Typical $t_{atom}$ on one modern GPU (order of magnitude): NEP $10^{-7}$–$10^{-8}$ s, DeePMD (compressed) and ACE $10^{-6}$–$10^{-7}$ s, Allegro and small MACE $10^{-5}$–$10^{-6}$ s, large universal models $10^{-4}$–$10^{-5}$ s.

:::exercise Is it feasible?
Write `wall_days(n_atoms, time_ns, dt_fs, t_atom)` and `max_time_ns(n_atoms, days, dt_fs, t_atom)`.

```python starter
def wall_days(n_atoms, time_ns, dt_fs, t_atom):
    return 0.0

def max_time_ns(n_atoms, days, dt_fs, t_atom):
    return 0.0
```

```python solution
def wall_days(n_atoms, time_ns, dt_fs, t_atom):
    return n_atoms * (time_ns * 1e6 / dt_fs) * t_atom / 86400

def max_time_ns(n_atoms, days, dt_fs, t_atom):
    return days * 86400 / (n_atoms * t_atom) * dt_fs / 1e6
```

```python tests
check(abs(wall_days(11000, 10, 1, 1e-5) - 12.73) < 0.01, "11 000 atoms, 10 ns at 10 us/atom: 12.7 days")
check(abs(wall_days(11000, 10, 1, 1e-7) - 0.1273) < 1e-3, "with NEP-like speed: 3 hours")
check(abs(max_time_ns(11000, 14, 1, 1e-5) - 11.0) < 0.1, "a 14-day job reaches 11 ns")
```

**Line by line.** One nanosecond is $10^6$ fs. These two lines often decide the choice of architecture before any discussion of accuracy.
:::

## 22.2 Generating the data

```python norun
# make_structures.py: perturbed cells of a monolayer (ASE)
import numpy as np
from ase.io import read, write
base = read("POSCAR_mono"); rng = np.random.default_rng(1); out = []
sc = base.repeat((4, 4, 1))
for k in range(40):                                            # in-plane strain + rattle
    a = sc.copy(); e = np.zeros((3, 3)); e[:2, :2] = rng.uniform(-0.04, 0.04, (2, 2)); e = (e + e.T) / 2
    a.set_cell(a.cell @ (np.eye(3) + e), scale_atoms=True); a.rattle(rng.choice([0.02, 0.05, 0.1]), seed=k); out.append(a)
for k in range(30):                                            # ripples commensurate with the cell
    a = sc.copy(); b = 2 * np.pi * a.cell.reciprocal(); m = [(1, 0), (0, 1), (1, -1)][k % 3]
    a.positions[:, 2] += rng.uniform(0.2, 1.0) * np.sin(a.positions @ (m[0] * b[0] + m[1] * b[1])); a.rattle(0.02, seed=100 + k); out.append(a)
for k, a in enumerate(out): write(f"calc/{k:04d}/POSCAR", a, format="vasp", direct=True, sort=True)
```

```text
# INCAR for labels (single point)
ENCUT = 520 ; PREC = Accurate ; EDIFF = 1E-6 ; NELM = 200 ; ALGO = Normal
ISMEAR = 0 ; SIGMA = 0.05 ; LASPH = .TRUE. ; LREAL = .FALSE. ; ADDGRID = .FALSE.
NSW = 0 ; ISIF = 2 ; ISYM = 0 ; LWAVE = .FALSE. ; LCHARG = .FALSE.
IVDW = 12                 # or leave out and add D3 in the MD code: decide once
# polar layers:  LDIPOL = .TRUE. ; IDIPOL = 3
```

```bash
#!/bin/bash
#SBATCH --job-name=labels
#SBATCH --partition=batch
#SBATCH --nodes=1 --ntasks=40
#SBATCH --mem=100G
#SBATCH --time=336:00:00
#SBATCH --array=0-6%4            # each task labels ten structures
source /path/to/oneapi/setvars.sh
for k in $(seq $((SLURM_ARRAY_TASK_ID*10)) $((SLURM_ARRAY_TASK_ID*10+9))); do
  d=$(printf "calc/%04d" $k); [ -d "$d" ] || continue
  cp INCAR KPOINTS POTCAR "$d"; ( cd "$d"; grep -q "General timing" OUTCAR 2>/dev/null || mpirun vasp_std > log )
done
```

Reject every run that did not converge electronically: `grep -L "aborting loop because EDIFF is reached" calc/*/OUTCAR` lists the files to discard.

## 22.3 Training and validation

```bash
#!/bin/bash
#SBATCH --job-name=mace_ft
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=336:00:00
source ~/.bashrc; conda activate mace
mace_run_train --name=mono_ft --foundation_model=medium-mpa-0 --multiheads_finetuning=False \
  --train_file=train.xyz --valid_file=valid.xyz --test_file=test.xyz \
  --energy_key=REF_energy --forces_key=REF_forces --stress_key=REF_stress --E0s=estimated \
  --energy_weight=10 --forces_weight=10 --lr=0.001 --scaling=rms_forces_scaling --batch_size=2 --max_num_epochs=100 \
  --ema --ema_decay=0.999 --amsgrad --clip_grad=1.0 --default_dtype=float64 --device=cuda --seed=3 --restart_latest
```

```python norun
# validate_phonons.py: phonopy + MACE for a monolayer
import numpy as np
from ase.io import read
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE
from mace.calculators import MACECalculator
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
calc = MACECalculator(model_paths="mono_ft.model", device="cuda", default_dtype="float64")
a = read("POSCAR_mono"); a.calc = calc
FIRE(FrechetCellFilter(a, mask=[1, 1, 0, 0, 0, 1])).run(fmax=1e-5, steps=2000)          # relax with the MLIP itself
ph = Phonopy(PhonopyAtoms(symbols=a.get_chemical_symbols(), cell=a.cell, scaled_positions=a.get_scaled_positions()), np.diag([8, 8, 1]))
ph.generate_displacements(distance=0.01); F = []
for s in ph.supercells_with_displacements:
    x = Atoms(s.symbols, cell=s.cell, scaled_positions=s.scaled_positions, pbc=True); x.calc = calc; F.append(x.get_forces())
ph.forces = F; ph.produce_force_constants(); ph.symmetrize_force_constants()
ph.auto_band_structure(plot=True).savefig("phonons.png", dpi=200)
```

```text
# in.lammps: production run (example for a pace potential; exchange pair_style for others)
units           metal
atom_style      atomic
boundary        p p p                       # vacuum in z, never coupled to the barostat
read_data       mono.data
pair_style      pace
pair_coeff      * * mono.yace Mo S
timestep        0.001
velocity        all create 300 4928 mom yes rot yes
fix             1 all npt temp 300 300 0.1 x 0 0 1 y 0 0 1 couple none
fix             2 all momentum 1000 linear 1 1 1
thermo          1000
run             1000000
```

### Validation checklist

| Check | Pass criterion (guide) |
|---|---|
| Test RMSE on held-out trajectories, per element and per direction | Energy 1–3 meV/atom; force < 5 % of the spread |
| Parity plot | No outliers, slope 1.00 ± 0.02 |
| Lattice constants, elastic constants | 0.3 %, 5 % |
| Phonons | < 0.2 THz mean error, no spurious imaginary modes |
| Dimer curves, compression | Repulsive at short distance |
| NVE drift | < 0.1 meV/atom/ps |
| MD at 1.5 T | No failure in 100 ps |
| 20 random production frames against DFT | Same errors as on the test set |
| Property not in training (defect, surface, barrier) | Report honestly |

:::quiz multi
Which items must be reported in a paper that uses an MLIP?
- [x] DFT functional, cutoff energy, k-point density, dispersion correction
- [x] Composition and size of the training set and how the test set was separated
- [x] Property validation against DFT in addition to RMSE
- [ ] The number of GPUs of the cluster
- [x] Model files and data in a repository
> Hardware is useful information but not needed for reproducibility. Without data and settings no one can judge or reuse the potential.
:::

## 22.4 Common failures and their causes

| Symptom | Likely cause | Remedy |
|---|---|---|
| Force error stuck at 50+ meV/Å | Inconsistent DFT settings, missing magnetism | Check labels, spins, k-points |
| Energy error large, forces fine | Wrong E0, mixed cells with different smearing | Refit references, use free energies |
| Atoms fuse in MD | No short distances in data | ZBL, compressed cells |
| Imaginary ZA modes | Unrelaxed cell, flat data | Relax with MLIP, add ripples |
| Wrong interlayer distance | Cutoff, no dispersion | $r_c>7$ Å or D3 |
| NVE drift | Direct forces, float32, neighbour limit | Conservative model, float64 |
| Good at 300 K, explodes at 1000 K | Extrapolation | Active learning |
| Results differ between seeds | Too few data | Committee, more data |

:::quiz single
Fine-tuning gives a force RMSE of 60 meV/Å that does not improve with more epochs, more data or a bigger model. What do you suspect?
- [ ] The learning rate
- [x] Noise or hidden variables in the labels: unconverged runs, different settings or different magnetic states
- [ ] Too many message-passing layers
- [ ] A too small batch size
> An error floor independent of model and data size is a property of the labels (or a missing input). Recompute a few structures with tighter settings and compare.
:::

## Capstone: a complete monolayer potential

The script performs the whole workflow on the toy honeycomb: generate data, fit, active learning in MD, validate on elasticity, bending and phonons, then run production MD and measure thermal contraction.

**What to build.** (1) A seed set of 5 structures. (2) A linear potential with an uncertainty. (3) Active learning at 300–900 K. (4) Validation table against the reference. (5) In-plane stress at fixed area versus temperature, whose sign shows thermal contraction or expansion.

**Plan before you code.** Which quantity in step 5 distinguishes contraction from expansion if the cell is fixed? (A sheet that wants to contract pulls on the frame: tensile stress, positive $\sigma$.)

:::answer Full solution with line-by-line explanation
```python
import numpy as np
from mlip import graphene, GrapheneToy, power_spectrum, LinearPotential, ridge, rmse, verlet, velocities, phonon_bands, neighbors
ref = GrapheneToy(); desc = lambda s, grad=True: power_spectrum(s, 3.4, 6, 4, grad=grad, n3=4); rng = np.random.default_rng(0); wE = 10.0

# ---------- 1. seed data: strain, rattle, ripples
def seed(k):
    r = np.random.default_rng(k); s = graphene(2.46 * (1 + 0.02 * r.uniform(-1, 1)), (3, 2, 1)); u = 0.02 * r.standard_normal(s.pos.shape)
    b = 2 * np.pi * np.linalg.inv(s.cell).T; m = [(1, 0), (0, 1), (1, -1)][k % 3]
    u[:, 2] += r.uniform(0, 0.15) * np.sin(s.pos @ (m[0] * b[0] + m[1] * b[1]) + r.uniform(0, 6)); return s.copy(pos=s.pos + u)
data = [seed(k) for k in range(5)]

# ---------- 2. model with leverage as uncertainty
def rows(s):
    G, dG = desc(s); E, F, _ = ref.compute(s); n = len(s)
    return np.vstack([wE * np.r_[1, G.mean(0)], np.hstack([np.zeros((3 * n, 1)), -dG.sum(0).reshape(G.shape[1], -1).T])]), np.r_[wE * E / n, F.ravel()]
class Model:
    def __init__(self, S):
        D = [rows(s) for s in S]; A, y = np.vstack([d[0] for d in D]), np.concatenate([d[1] for d in D]); self.sc = np.sqrt((A ** 2).mean(0)) + 1e-12
        self.pot = LinearPotential(desc, ridge(A, y, 1e-8)); H = (A / self.sc).T @ (A / self.sc)
        self.C = np.linalg.inv(H + 1e-8 * np.linalg.eigvalsh(H)[-1] * np.eye(len(H))); self.ref = max(self.lev(s) for s in S)
    def lev(self, s):
        b = np.hstack([np.ones((len(s), 1)), desc(s, False)[0]]) / self.sc; return float(np.einsum("ik,kl,il->i", b, self.C, b).max())
model = Model(data); print(f"seed set: {len(data)} structures")

# ---------- 3. active learning
for T in (300, 600, 900):
    s = graphene(2.46, (3, 2, 1)); v = velocities(s, T, seed=T); steps = new = 0
    while steps < 300 and new < 12:
        s2, v2, _ = verlet(s, model.pot, v, 0.8, 10, gamma=0.02, T=T, seed=steps + T); steps += 10
        if model.lev(s2) > 2 * model.ref: data.append(s2); model = Model(data); new += 1
        s, v = s2, v2
    print(f"T = {T} K: {new} new labels, total {len(data)}")

# ---------- 4. validation
def lattice(p):
    a = np.linspace(2.44, 2.48, 9); c = np.polyfit(a - 2.46, [p.energy(graphene(x)) for x in a], 3); r = np.roots(np.polyder(c)).real; return 2.46 + r[np.argmin(abs(r))]
def stiffness(p, a, h=5e-3):
    A0 = a * a * np.sqrt(3) / 2; E = [p.energy(graphene(a * (1 + e))) for e in (-h, 0, h)]
    return (E[0] - 2 * E[1] + E[2]) / h ** 2 / A0 / 4 * 16.022                       # 2D bulk modulus, N/m
K = 4 * np.pi / 3 / 2.46; Q = np.array([[0.25 * K, 0, 0], [0.5 * K, 0, 0], [K, 0, 0]])
print(f"{'':12s} a0 (A)   B_2D (N/m)   ZA at K/4, K/2, K (THz)   top mode at K/4")
for name, p in (("reference", ref), ("potential", model.pot)):
    a = lattice(p); w = phonon_bands(graphene(a), p, (6, 6, 1), Q); print(f"{name:12s} {a:.4f} {stiffness(p, a):10.1f}      {w[0, 0]:6.2f} {w[1, 0]:6.2f} {w[2, 0]:6.2f} {w[0, -1]:18.2f}")

# ---------- 5. production: stress of a clamped sheet
def tension(p, T, n=(3, 3, 1), blocks=30):
    """Mean in-plane stress (N/m) = [dE/d(biaxial strain)/2 - N kB T] / A, averaged over MD frames."""
    s = graphene(lattice(p), n); v = velocities(s, T, 1); A = np.linalg.norm(np.cross(s.cell[0], s.cell[1])); out = []; h = 1e-3 * np.diag([1.0, 1.0, 0])
    s, v, _ = verlet(s, p, v, 0.8, 400, gamma=0.02, T=T)
    for k in range(blocks):
        s, v, _ = verlet(s, p, v, 0.8, 20, gamma=0.02, T=T, seed=k)
        out.append(((p.energy(s.strained(h)) - p.energy(s.strained(-h))) / 4e-3 - len(s) * 8.617333e-5 * T) / A * 16.022)
    x = np.array(out); return x.mean(), x.std() / np.sqrt(len(x) / 4)
for T in (300, 900):
    for name, p in (("reference", ref), ("potential", model.pot)):
        m, e = tension(p, T); print(f"clamped sheet, {T} K, {name:10s}: stress {m:+.2f} +- {e:.2f} N/m")
```

**Seed.** Five structures with strain, small noise and small ripples cover the harmonic region in and out of the plane.

**Active learning.** The leverage threshold is relative to the training set, as in Module 18. New labels are frames from the model's own dynamics.

**Validation.** Lattice constant and stiffness test the second derivative in the plane, the ZA branch the bending. Everything is computed at the *model's* lattice constant. With only seven labelled structures the ZA branch is right to about 1 % at K/4 and K/2, while the 2D bulk modulus is 10 % too low: the model has seen little pure biaxial strain. Add five strained flat cells and check again.

**Production.** The strain derivative of the energy and the kinetic term $-Nk_BT/A$ give the stress. It is positive and grows with temperature: the clamped sheet pulls on its frame, so a free sheet would **contract** on heating although its bonds get longer (Module 19). Ripples shorten the projected area faster than bonds expand. This is the mechanism behind the negative thermal expansion of graphene, and the learned potential reproduces it without ever having been trained on it.
:::

## 22.5 Publishing

Share: training and test data (extended XYZ), DFT inputs, model file with version of the code, training script, a validation notebook, and a statement of the domain of validity ("tested for monolayer 2H-MoS₂, 0–900 K, strain −4 to +8 %, no edges"). Repositories: Zenodo, Materials Cloud, Hugging Face, ColabFit, OpenKIM.

## Review quiz

:::quiz single
The first question when choosing a potential is
- [ ] its number of parameters
- [ ] its GitHub stars
- [ ] its activation function
- [x] whether the relevant physics (spin, charge, field) is in its inputs
> No amount of training repairs a missing input.
:::

:::quiz single
11 000 atoms, 10 ns, 1 fs step and 10 μs per atom and step take about
- [ ] 13 hours
- [x] 13 days
- [ ] 1 year
- [ ] 1 day
> 1.1·10⁴ × 10⁷ × 10⁻⁵ s = 1.1·10⁶ s.
:::

:::quiz multi
Good test sets are
- [x] separated by trajectory or structure type
- [x] taken at conditions of the planned production run
- [ ] random frames of the training trajectory
- [x] supplemented by property tests
> Random frames are nearly copies of training data.
:::

:::quiz single
An npt command for a free-standing layer should couple
- [x] x and y only
- [ ] no direction ever
- [ ] z only
- [ ] x, y and z isotropically
> The vacuum carries no pressure.
:::

:::quiz single
An error floor independent of model size and data size indicates
- [ ] a slow GPU
- [x] noisy or inconsistent labels, or a missing input
- [ ] overfitting
- [ ] a too small learning rate
> Test by recomputing some labels with tighter settings.
:::

## Challenge questions

1. **Budget.** You have 5000 node-hours. A single point on 48 atoms takes 0.5 node-hours. How would you divide the budget for a potential of a doped monolayer?

:::answer Answer
A sensible plan: 5 % for convergence tests (cutoff, k-points, smearing: they bound the achievable accuracy); 20 % (2000 structures would be 1000 node-hours) for seed and active learning, starting from a fine-tuned universal model, so that probably 500 are enough; 20 % reserved for *validation*: phonons, defect energies, AIMD at two temperatures; the rest for the actual physics. Spending everything on training data and nothing on validation is the common mistake.
:::

2. **When not to use an MLIP?**

:::answer Answer
When a few static DFT calculations answer the question; when the electronic structure itself is the target (use ML Hamiltonians or DFT on MLIP geometries); when the state changes along the path in a way the inputs do not describe (spin crossover, charge transfer, excited states); and when the required accuracy is below the noise of the reference method, for which a better reference and delta-learning are needed first.
:::

**Read next.** Jacobs et al., arXiv:2503.09814 (practical guide). Deringer, Caro and Csányi, *Adv. Mater.* 31, 1902765 (2019). Unke et al., "Machine learning force fields", *Chem. Rev.* 121, 10142 (2021). Lysogorskiy, Bochkarev and Drautz, "Efficient machine learning interatomic potentials", arXiv:2611.22444 (2026).
