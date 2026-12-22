---
title: "Spins, Fields and Electrons: Magnetic Potentials and ML Hamiltonians"
part: Part IV · Beyond Short-Range Energies
focus: ★★ Important
time: 7 h
summary: Potentials that depend on more than positions. The symmetry of a spin-lattice energy with and without spin-orbit coupling, magnetic moment tensor and magnetic ACE models, spin graph networks, effective fields and spin-lattice dynamics, learning exchange constants from energies, altermagnets as a test case, electric fields and response, and machine-learned Hamiltonians.
---

Module 01 defined the PES for one electronic state. A magnetic crystal has many: ferromagnetic, antiferromagnetic, non-collinear. A model without spin input returns one energy for a geometry and cannot tell them apart.

## 17.1 The spin–lattice energy surface

Define $E(\{\mathbf r_i\},\{\mathbf m_i\})$ by constrained DFT: fix the moments, minimise over everything else. Its symmetries:

1. **Time reversal**: $E(\{-\mathbf m_i\}) = E(\{\mathbf m_i\})$. Only even orders in $\mathbf m$ appear.
2. **Without spin–orbit coupling**, spin space and real space rotate independently: $E(\{Q\mathbf r\},\{S\mathbf m\}) = E$ for any $Q\in O(3)$, $S\in SO(3)$. Spins enter only through $\mathbf m_i\cdot\mathbf m_j$ (and products of these).
3. **With spin–orbit coupling** only the joint rotation remains: $E(\{Q\mathbf r\},\{\det(Q)\,Q\mathbf m\}) = E$, where $\det Q$ appears because $\mathbf m$ is an **axial** vector (type $1e$). New invariants are allowed: $(\mathbf m_i\cdot\hat{\mathbf r}_{ij})(\mathbf m_j\cdot\hat{\mathbf r}_{ij})$ (anisotropic exchange), $\mathbf D_{ij}\cdot(\mathbf m_i\times\mathbf m_j)$ (Dzyaloshinskii–Moriya), $(\mathbf m_i\cdot\mathbf n)^2$ (single-ion anisotropy).

**The derivative with respect to a moment** is the effective field $\mathbf B_i = -\partial E/\partial\mathbf m_i$, the magnetic analogue of the force.

**Rotation invariance gives a torque sum rule.** Without SOC, rotate all spins by $\delta\mathbf m_i = \boldsymbol\omega\times\mathbf m_i$: $0 = \sum_i\frac{\partial E}{\partial\mathbf m_i}\cdot(\boldsymbol\omega\times\mathbf m_i)$, so $\sum_i\mathbf m_i\times\mathbf B_i = 0$. With SOC, spin and lattice exchange angular momentum: $\sum_i\mathbf m_i\times\mathbf B_i+\sum_i\mathbf r_i\times\mathbf F_i = 0$. This identity is a sharp test for any magnetic MLIP.

:::quiz multi
In a model **without** spin–orbit coupling, which terms are allowed in the energy?
- [x] $(\mathbf m_i\cdot\mathbf m_j)\,f(r_{ij})$
- [x] $(\mathbf m_i\cdot\mathbf m_j)^2$
- [ ] $(\mathbf m_i\cdot\hat{\mathbf r}_{ij})(\mathbf m_j\cdot\hat{\mathbf r}_{ij})$
- [ ] $\mathbf m_i\cdot(\mathbf m_j\times\mathbf m_k)$
> The third needs coupling between spin and space (SOC). The triple product is odd under time reversal; only its square or products of two such terms are allowed.
:::

## 17.2 From Heisenberg to machine learning

The classical model is $E = E_0(\mathbf r)-\frac12\sum_{ij}J(r_{ij})\,\mathbf m_i\cdot\mathbf m_j+\sum_iL(|\mathbf m_i|)$ with the Landau term $L = am^2+bm^4+cm^6$ that fixes the moment length.

**Magnetic versions of known models.**

- **mMTP** (Novikov et al., 2022): collinear moments enter the radial functions of moment tensors, $f_\mu(r,z_i,z_j,m_i,m_j) = \sum_{\beta\gamma\delta}c\,\varphi_\beta(r)\psi_\gamma(m_i)\psi_\delta(m_j)$.
- **Magnetic ACE** (Drautz, 2020): the one-particle basis gets a spin factor, $\phi_v = R_{nl}(r)Y_{lm}(\hat{\mathbf r})\,M_{n'l'}(|\mathbf m|)Y_{l'm'}(\hat{\mathbf m})$. Without SOC, couple lattice and spin angular momenta to zero *separately*; with SOC couple them to total zero.
- **mHDNNP**: spin-dependent symmetry functions with weights $1\pm s_is_j$.
- **SpinGNN**, **DeepSPIN** (a pseudo-atom placed at $\mathbf r_i+\eta\mathbf m_i$ represents the moment), **NEP-SPIN**, **MagNet**, and in 2026 **HotPP-Spin** and **STEP**, equivariant networks taking $\mathbf m_i$ as $1e$ input with time-reversal parity.
- **CHGNet** predicts moments but does not take them as input.

**A minimal magnetic descriptor.** With densities $A_{i,nlm} = \sum_jg_nY_{lm}$ and the spin-weighted density $\mathbf A^{\mathbf m}_{i,nlm} = \sum_jg_nY_{lm}\,\mathbf m_j$, the products $\mathbf m_i\cdot\mathbf A^{\mathbf m}_{i,n00}$ give a learnable distance-dependent $J(r)$, and $\sum_m\mathbf m_i\cdot\mathbf A^{\mathbf m}_{i,nlm}A_{i,n'lm}$ makes the exchange depend on the environment (spin–lattice coupling, superexchange angles).

:::exercise Learn exchange from total energies
For given spins, $E = -\sum_nJ_n\,C_n$ with shell correlations $C_n = \frac12\sum_{i}\sum_{j\in\text{shell }n(i)}\mathbf m_i\cdot\mathbf m_j$. Write `shell_correlation(s, m, r_lo, r_hi)` (use `mlip.neighbors`) and `fit_exchange(systems, spins, E, shells)` returning `(E0_per_atom, J_1, J_2, ...)` by least squares.

```python starter
import numpy as np
from mlip import neighbors

def shell_correlation(s, m, r_lo, r_hi):
    return 0.0

def fit_exchange(systems, spins, E, shells):
    return np.zeros(1 + len(shells))
```

```python solution
import numpy as np
from mlip import neighbors

def shell_correlation(s, m, r_lo, r_hi):
    i, j, D, d = neighbors(s, r_hi)
    k = d > r_lo
    return 0.5 * np.sum(m[i[k]] * m[j[k]])

def fit_exchange(systems, spins, E, shells):
    A = [[len(s)] + [-shell_correlation(s, m, lo, hi) for lo, hi in shells] for s, m in zip(systems, spins)]
    return np.linalg.lstsq(np.array(A, float), np.asarray(E, float), rcond=None)[0]
```

```python tests
import numpy as np
from mlip import bcc
s = bcc(2.87, 3); shells = [(2.0, 2.6), (2.7, 3.0)]; rng = np.random.default_rng(0)
def spins(k):
    v = np.random.default_rng(k).standard_normal((len(s), 3)); return v / np.linalg.norm(v, axis=1, keepdims=True)
fm = np.tile([0, 0, 1.0], (len(s), 1))
check_close(shell_correlation(s, fm, 2.0, 2.6) / len(s), 4.0, "ferromagnet: 8 neighbours, counted once per pair", tol=1e-9)
true = np.array([-8.2, 0.020, 0.012])
M = [spins(k) for k in range(12)] + [fm]
E = [len(s) * true[0] - true[1] * shell_correlation(s, m, *shells[0]) - true[2] * shell_correlation(s, m, *shells[1]) for m in M]
check_close(fit_exchange([s] * 13, M, E, shells), true, "J1 and J2 recovered from total energies", tol=1e-9)
```

**Line by line.** `m[i] * m[j]` summed over components is the dot product. This linear model is the $l = 0$, $\nu = 1$ member of the magnetic ACE. Non-collinear random spin states give independent rows; using only FM and one AFM state could not determine two exchange constants and $E_0$ reliably.
:::

## 17.3 Dynamics of spins and atoms

A classical spin precesses around its field, $\hbar\dot{\mathbf S}_i = -\mathbf S_i\times\mathbf H_i$ up to sign convention. For a unit vector $\mathbf e_i$ with moment $\mu_i$ and $\mathbf B_i = -\frac1{\mu_i}\partial E/\partial\mathbf e_i$, the Landau–Lifshitz–Gilbert equation is

$$\dot{\mathbf e}_i = -\frac{\gamma}{1+\alpha^2}\,\mathbf e_i\times\big[\mathbf B_i+\alpha\,\mathbf e_i\times\mathbf B_i\big].$$

The first term conserves energy: $\dot E = -\mu\mathbf B\cdot\dot{\mathbf e} = 0$ as $\mathbf B\perp(\mathbf e\times\mathbf B)$. The second lowers it at the rate $-\alpha\gamma\mu|\mathbf e\times\mathbf B|^2/(1+\alpha^2)$. Together with $M\ddot{\mathbf r} = \mathbf F$ and one MLIP supplying both $\mathbf F$ and $\mathbf B$, this is spin–lattice dynamics (LAMMPS `SPIN` package). It gives magnons with phonon damping, magnon–phonon coupling, and Curie temperatures including lattice vibrations.

**Training data**: constrained non-collinear DFT (VASP `I_CONSTRAINED_M`, `M_CONSTR`, `LAMBDA`) at several spin configurations *for each* geometry, with energies, forces and the constraining fields as labels.

## 17.4 Altermagnets and layered magnets: a stringent test

In an altermagnet two sublattices with opposite moments are related by a rotation, not by translation or inversion. Non-relativistic spin splitting of the electronic bands comes with a **chirality splitting of magnons**: exchange constants $J(\mathbf R)\neq J(C\mathbf R)$ for the same distance on one sublattice, because the non-magnetic environment differs.

**Consequence for models.** A Heisenberg model with $J(r)$ depending on distance only gives $J(\mathbf R) = J(C\mathbf R)$ and misses the splitting completely. The minimal invariant must be three-body: $\mathbf m_i\cdot\mathbf m_j$ times a function of the environment of the bond, $\sum_mA_{i,nlm}(\mathbf m_i\cdot\mathbf A^{\mathbf m}_{i,n'lm})$ with $l\ge2$ ($l = 2$ for $d$-wave, $l = 4$ for $g$-wave such as CrSb). This is a useful criterion: before trusting an MLIP for an altermagnet, check that it can represent direction-dependent exchange at equal distance.

**2D magnets** (CrI₃, VI₃, Fe₃GeTe₂): long-range order in two dimensions needs anisotropy (Mermin–Wagner). The anisotropy energy is 0.1–1 meV per magnetic atom, far below the usual error of an MLIP. So SOC terms must be learned *separately*, from differences $E(\mathbf m\parallel z)-E(\mathbf m\parallel x)$, not as part of one total energy.

:::quiz single
Why can a universal potential without spin input not find the Curie temperature of CrI₃?
- [ ] Because its cutoff is too short
- [x] Its energy does not depend on the spin configuration, so there is nothing to disorder
- [ ] Because iodine is heavy
- [ ] Because it predicts forces only
> Such a model describes the lattice on one (usually ferromagnetic or lowest-energy) magnetic surface. Spin fluctuations are outside its input space.
:::

## 17.5 Electric fields and response

Couple the model to a uniform field $\boldsymbol{\mathcal E}$ through the **electric enthalpy** $\mathcal F(\mathbf r,\boldsymbol{\mathcal E}) = E-\boldsymbol{\mathcal E}\cdot\mathbf P$. All responses are derivatives of one function:

$$\mathbf P = -\frac{\partial\mathcal F}{\partial\boldsymbol{\mathcal E}},\quad\alpha = -\frac{\partial^2\mathcal F}{\partial\boldsymbol{\mathcal E}^2},\quad Z^*_i = -\frac{\partial^2\mathcal F}{\partial\boldsymbol{\mathcal E}\,\partial\mathbf r_i}.$$

Equivariant models with the field as an additional $1o$ input (FieldSchNet, unified differentiable response models, NEP with dipole and polarisability versions, called TNEP) give infrared and Raman spectra, and ferroelectric switching.

## 17.6 Learning the Hamiltonian

Instead of $E$, learn the Kohn–Sham matrix in a localised basis, $H_{i\alpha,j\beta}(\{\mathbf r\})$. It is nearsighted, so blocks depend on local environments. The block between orbitals with $l_1$ and $l_2$ transforms as

$$H_{ij}\to D^{l_1}(R)\,H_{ij}\,D^{l_2}(R)^T,\qquad l_1\otimes l_2 = |l_1-l_2|\oplus\dots\oplus(l_1+l_2),$$

so a network predicts irreducible vectors $h^{(L)}$ and assembles blocks with Clebsch–Gordan coefficients: **DeepH-E3**, **HamGNN**, **QHNet**, **MACE-H**, **SLEM/DeePTB** (tight-binding). With SOC the spin indices add $\frac12\otimes\frac12 = 0\oplus1$. Bands, Berry curvature, spin and orbital Hall conductivity, and transport for $10^4$ atoms (moiré, disorder, phonon displacements) follow by diagonalisation or Green's functions.

**Combining the two**: an MLIP generates finite-temperature snapshots, an ML Hamiltonian gives their electronic structure, and the average of the response over snapshots includes electron–phonon scattering non-perturbatively.

## Applicability in 2D and 3D

| | 3D | 2D |
|---|---|---|
| Spin–lattice potentials | Fe (bcc–fcc), Fe–Al, MnO, CrN | CrI₃, Fe₃GeTe₂, CrTe₂: exchange depends strongly on strain and stacking |
| Moment prediction (CHGNet) | Oxide cathodes | Limited by missing 2D magnetic data |
| ML Hamiltonians | Bulk with defects | The main success: twisted bilayers with >10⁴ atoms |

:::quiz multi
Which properties follow from a machine-learned Hamiltonian but not from an ordinary interatomic potential?
- [x] Electronic band structure
- [x] Spin and orbital Hall conductivity
- [ ] Phonon frequencies
- [x] Ballistic electron transmission
> Phonons need only E(R). Everything that involves electronic states needs H (or its Green's function).
:::

## Review quiz

:::quiz single
Time-reversal symmetry requires that the energy contains
- [x] only even total powers of the magnetic moments
- [ ] only odd powers
- [ ] no moments
- [ ] only single-ion terms
> E(−m) = E(m).
:::

:::quiz single
The Dzyaloshinskii–Moriya term is allowed only
- [ ] in ferromagnets
- [ ] for collinear spins
- [ ] in 3D
- [x] with spin–orbit coupling and broken inversion symmetry of the bond
> It couples m_i × m_j to a lattice-fixed vector.
:::

:::quiz multi
An isotropic Heisenberg model with J depending only on distance
- [x] can give a Curie temperature in 3D
- [x] cannot give altermagnetic magnon splitting
- [ ] contains the magnetic anisotropy
- [x] is linear in the exchange constants
> Direction-dependent exchange at equal distance needs information on the environment.
:::

:::quiz single
A block of the Hamiltonian between p and d orbitals transforms as
- [ ] $1$
- [ ] $0\oplus2$
- [x] $1\oplus2\oplus3$
- [ ] $4$
> 1 ⊗ 2.
:::

:::quiz single
Born effective charges are
- [ ] always integers
- [ ] Mulliken charges
- [x] mixed second derivatives of the electric enthalpy with respect to field and position
- [ ] first derivatives of the energy
> Z* = −∂²F/∂E∂r.
:::

## Challenge questions

1. **Spin–lattice torque balance.** With SOC, explain in words the identity $\sum\mathbf m\times\mathbf B+\sum\mathbf r\times\mathbf F = 0$.

:::answer Answer
Rotating spins and lattice together leaves the energy unchanged. So any torque that the spins feel from the anisotropy is balanced by an opposite mechanical torque on the lattice: total angular momentum is conserved. It is the microscopic origin of the Einstein–de Haas effect. Without SOC the two sums vanish separately.
:::

2. **How many configurations?** You need energies to resolve a magnetic anisotropy of 0.5 meV/cell with a total-energy model whose error is 1 meV/atom. What is a better strategy?

:::answer Answer
Learn the difference directly. Force-theorem calculations give $\Delta E = E(\hat m_1)-E(\hat m_2)$ with noise of about 0.01 meV. Fit a separate equivariant model for the anisotropy tensor $K_{\alpha\beta}$ (type $0e+2e$) from local environments and add $\sum_i\mathbf e_iK_i\mathbf e_i$ to the scalar-relativistic potential. Errors of the large part cancel exactly, because it does not depend on the spin direction.
:::

**Read next.** Novikov et al., *npj Comput. Mater.* 8, 13 (2022). Drautz, *Phys. Rev. B* 102, 024104 (2020). Yu et al., "Spin-dependent graph neural network potential", *Phys. Rev. B* 109, 144426 (2024), arXiv:2203.02853. HotPP-Spin, arXiv:2608.30338 (2026); STEP, arXiv:2607.17129 (2026). Li et al., "DeepH", *Nature Comput. Sci.* 2, 367 (2022). Šmejkal, Sinova and Jungwirth, *Phys. Rev. X* 12, 040501 (2022).
