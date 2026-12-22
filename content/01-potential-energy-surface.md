---
title: "The Potential Energy Surface: What an ML Potential Learns"
part: Part I · Foundations
focus: ★★★ Essential
time: 5 h
summary: Where the energy function E(R) comes from. The Born-Oppenheimer separation derived term by term, the Hellmann-Feynman theorem and Pulay forces, stress and the virial, the Taylor expansion behind elasticity and phonons, and the classical potentials that came before machine learning. Why a pair potential cannot describe silicon or graphene, proved with the Cauchy relation.
---

A machine-learning potential (MLIP, machine-learned interatomic potential) is a function that takes atomic positions and chemical species and returns the energy, with forces and stress as its derivatives. It replaces the step where density functional theory (DFT) solves for the electrons. Before learning how to build such a function we need to know exactly which function it is, where it comes from, and which properties it must have.

## 1.1 The Born–Oppenheimer surface

Electrons (positions $\mathbf r$, mass $m$) and nuclei (positions $\mathbf R$, masses $M_I$) obey

$$\hat H = \underbrace{-\sum_I\frac{\hbar^2}{2M_I}\nabla_I^2}_{\hat T_n} + \underbrace{\hat T_e + V_{ee}(\mathbf r) + V_{en}(\mathbf r,\mathbf R) + V_{nn}(\mathbf R)}_{\hat H_{el}(\mathbf R)} .$$

**Step 1: solve the electrons with the nuclei clamped.** For every fixed $\mathbf R$,

$$\hat H_{el}(\mathbf R)\,\phi_k(\mathbf r;\mathbf R) = E_k(\mathbf R)\,\phi_k(\mathbf r;\mathbf R),\qquad \langle\phi_k|\phi_l\rangle_{\mathbf r} = \delta_{kl}.$$

**Step 2: expand the full wavefunction** in this complete set, $\Psi(\mathbf r,\mathbf R) = \sum_l\chi_l(\mathbf R)\phi_l(\mathbf r;\mathbf R)$, insert it in $\hat H\Psi = \mathcal E\Psi$ and project on $\phi_k$. The kinetic operator acts on both factors:

$$\nabla_I^2(\chi_l\phi_l) = \phi_l\nabla_I^2\chi_l + 2\nabla_I\phi_l\cdot\nabla_I\chi_l + \chi_l\nabla_I^2\phi_l ,$$

so that

$$\left[\hat T_n + E_k(\mathbf R)\right]\chi_k - \sum_{l,I}\frac{\hbar^2}{2M_I}\Big[2\langle\phi_k|\nabla_I\phi_l\rangle\cdot\nabla_I + \langle\phi_k|\nabla_I^2\phi_l\rangle\Big]\chi_l = \mathcal E\chi_k .$$

**Step 3: neglect the coupling between surfaces.** Differentiating $\hat H_{el}\phi_l = E_l\phi_l$ and projecting on $\phi_k$, $k\ne l$, gives

$$\langle\phi_k|\nabla_I\phi_l\rangle = \frac{\langle\phi_k|(\nabla_I\hat H_{el})|\phi_l\rangle}{E_l - E_k}.$$

The off-diagonal terms are therefore small when the electronic levels are well separated compared with the nuclear kinetic energy, which itself is small because $m/M\sim10^{-3}$–$10^{-5}$. What remains is the nuclei moving on a single surface,

$$\left[\hat T_n + E_0(\mathbf R)\right]\chi = \mathcal E\chi,\qquad\text{or classically}\qquad M_I\ddot{\mathbf R}_I = -\nabla_I E_0(\mathbf R).$$

$E(\mathbf R)\equiv E_0(\mathbf R)$ is the **potential energy surface** (PES). It is the only object an ordinary MLIP learns.

:::warn When there is no single surface to learn
Metals have no gap, yet adiabatic MD usually works because electronic excitations are quickly dissipated; the electronic free energy at the smearing temperature replaces $E_0$. The single-surface picture fails for photochemistry, strong electron–phonon effects such as Kohn anomalies tied to a specific electronic temperature, and materials whose magnetic state changes along the trajectory. For the last case the model needs spins as inputs (Module 17).
:::

:::quiz single
Which quantity controls the size of the neglected coupling between two Born–Oppenheimer surfaces?
- [ ] The total energy of the crystal
- [x] The matrix element of ∇H divided by the energy separation of the two electronic states
- [ ] The nuclear charge alone
- [ ] The size of the plane-wave basis
> Projecting the differentiated eigenvalue equation gives ⟨φₖ|∇φₗ⟩ = ⟨φₖ|∇H|φₗ⟩/(Eₗ − Eₖ): small gaps mean strong coupling and a breakdown of the single-surface picture.
:::

## 1.2 Forces: the Hellmann–Feynman theorem

Differentiate $E = \langle\phi|\hat H_{el}|\phi\rangle$ with respect to a nuclear coordinate $\lambda$:

$$\frac{dE}{d\lambda} = \Big\langle\frac{d\phi}{d\lambda}\Big|\hat H\Big|\phi\Big\rangle + \Big\langle\phi\Big|\frac{\partial\hat H}{\partial\lambda}\Big|\phi\Big\rangle + \Big\langle\phi\Big|\hat H\Big|\frac{d\phi}{d\lambda}\Big\rangle .$$

If $\phi$ is an exact eigenstate, the first and third terms combine to $E\,\frac{d}{d\lambda}\langle\phi|\phi\rangle = 0$, because the norm is constant. Hence

$$\boxed{\;F_\lambda = -\frac{dE}{d\lambda} = -\Big\langle\phi\Big|\frac{\partial\hat H}{\partial\lambda}\Big|\phi\Big\rangle\;}$$

One self-consistent calculation gives the energy **and all $3N$ forces** at almost no extra cost. This is why training sets are rich in forces: a cell of 100 atoms gives 1 energy and 300 force components.

If the basis functions move with the atoms (localised orbitals, or plane waves when the cell changes), $\phi$ is optimal only inside the basis, the two terms do not cancel, and the remainder is the **Pulay force** (or Pulay stress). In practice an unconverged plane-wave cutoff leaves an error in the stress, and a model trained on it learns that error.

:::tip For VASP users
Use the same `ENCUT`, `PREC=Accurate`, k-point *density*, smearing and `LASPH` for every training structure. Mixed settings appear to the model as noise that no architecture can fit. For cells that change volume, use an `ENCUT` about 30 % above the largest `ENMAX` to suppress Pulay stress.
:::

## 1.3 Stress and the virial

Apply a homogeneous strain: $\mathbf r_i\to(1+\varepsilon)\mathbf r_i$ and the same for the cell vectors. Interatomic vectors transform as $r_{ij}^\alpha\to r_{ij}^\alpha + \sum_\beta\varepsilon_{\alpha\beta}r_{ij}^\beta$. The stress is

$$\sigma_{\alpha\beta} = \frac1V\frac{\partial E}{\partial\varepsilon_{\alpha\beta}} = \frac1V\sum_{\text{pairs }(i,j)}\sum_\gamma\frac{\partial E}{\partial r_{ij}^\gamma}\frac{\partial r_{ij}^\gamma}{\partial\varepsilon_{\alpha\beta}} = \frac1V\sum_{(i,j)}\frac{\partial E}{\partial r_{ij}^\alpha}\,r_{ij}^\beta .$$

For a two-dimensional sheet the volume contains an arbitrary vacuum. The physical quantity is the in-plane stress per unit **length**, $\sigma^{2D}_{\alpha\beta} = \frac1A\,\partial E/\partial\varepsilon_{\alpha\beta} = L_z\sigma_{\alpha\beta}$ in N/m (1 eV/Å² = 16.02 N/m).

:::quiz multi
A monolayer is computed in a cell with height $L_z = 20$ Å, then again with $L_z = 40$ Å. Which quantities stay the same (for a converged vacuum)?
- [x] The energy per atom
- [ ] The three-dimensional stress in kbar printed by the DFT code
- [x] The 2D stress $L_z\sigma$ in N/m
- [x] The forces
> The code divides by the volume including vacuum, so the printed stress halves. Training on raw 3D stresses of cells with different vacuum gives inconsistent labels; use the virial (V times σ) or convert to 2D stress.
:::

## 1.4 What the derivatives of E mean

Around a minimum $\mathbf R^0$, with displacements $u$,

$$E = E_0 + \frac12\sum\Phi^{(2)}_{i\alpha,j\beta}u_{i\alpha}u_{j\beta} + \frac1{3!}\sum\Phi^{(3)}_{i\alpha,j\beta,k\gamma}u_{i\alpha}u_{j\beta}u_{k\gamma} + \dots$$

| Derivative of E | Physical property |
|---|---|
| 0th, E(V) | Equation of state, phase stability |
| 1st | Forces, stress: relaxation, molecular dynamics |
| 2nd, $\Phi^{(2)}$, $C_{ijkl}$ | Phonons, elastic constants |
| 3rd and 4th | Thermal expansion, phonon lifetimes, lattice thermal conductivity |

A model with small energy and force errors can still have poor second and third derivatives, since errors are amplified by differentiation. If the error in $E$ varies on a length $\ell$ with amplitude $\delta$, then forces are wrong by $\delta/\ell$ and force constants by $\delta/\ell^2$. This is why smooth architectures matter (Module 14) and why phonons are a standard test.

## 1.5 Potentials before machine learning

- **Pair**: Lennard-Jones, Buckingham, Morse: $E = \frac12\sum_{i\neq j}v(r_{ij})$.
- **Embedded atom (EAM)**: $E = \frac12\sum v(r_{ij}) + \sum_iF(\rho_i)$, $\rho_i = \sum_jf(r_{ij})$. The nonlinear $F$ (about $-\sqrt\rho$) makes bonds weaker when an atom has many neighbours: metals.
- **Angular**: Stillinger–Weber, $E = \sum v_2(r_{ij}) + \sum\lambda\,h(r_{ij})h(r_{ik})(\cos\theta_{jik} - \cos\theta_0)^2$: tetrahedral semiconductors.
- **Bond order**: Tersoff, REBO/AIREBO: $E = \frac12\sum f_c(r_{ij})[f_R(r_{ij}) + b_{ij}f_A(r_{ij})]$ with $b_{ij}$ depending on the environment: carbon, graphene.
- **Reactive with charges**: ReaxFF, COMB.

They are fast and physically motivated, but the functional form is fixed, so accuracy stops improving when more data are added. An MLIP keeps the *symmetries* and *locality* of these forms and replaces the fixed form with a flexible, systematically improvable one.

### Why pair potentials fail: the Cauchy relation

Take any crystal in which every atom is a centre of inversion, with energy per volume $\frac{1}{2V_0}\sum_{\mathbf r}v(r)$ from one atom per cell. Under strain, $r'^2 = r^2 + 2\sum r_\alpha r_\beta\eta_{\alpha\beta}$ with the Lagrangian strain $\eta$. Writing $v$ as a function of $s = r^2$ and differentiating twice,

$$C_{\alpha\beta\gamma\delta} = \frac{\partial^2(E/V_0)}{\partial\eta_{\alpha\beta}\partial\eta_{\gamma\delta}} = \frac{2}{V_0}\sum_{\mathbf r}\frac{d^2v}{ds^2}\,r_\alpha r_\beta r_\gamma r_\delta .$$

The product $r_\alpha r_\beta r_\gamma r_\delta$ is symmetric under **every** permutation of its indices, so $C_{xxyy} = C_{xyxy}$:

$$\boxed{\;C_{12} = C_{44}\;}\quad\text{at zero pressure, for any pair potential whatsoever.}$$

Measured values show the violation: Cu has $C_{12}\approx121$ and $C_{44}\approx75$ GPa, Al 61 and 28 GPa, Au about 163 and 42 GPa. No choice of $v(r)$, however flexible, and no amount of training data can repair this. **Many-body terms are necessary.**

```python
import numpy as np
from mlip import fcc, LennardJones, StillingerWeber, diamond, relax

def cubic_constants(make, a0, pot, h=2e-3):
    """C11, C12, C44 (GPa) from energies; atoms are relaxed under shear (needed in diamond)."""
    s = make(a0); V = abs(np.linalg.det(s.cell)); E0 = pot.energy(s)
    def dE(eps, rel=False):
        t = s.strained(eps)
        return ((relax(t, pot, 400, 1e-6)[1] if rel else pot.energy(t)) - E0) / V
    e = np.zeros((3, 3)); e[0, 0] = h
    C11 = (dE(e) + dE(-e)) / h ** 2
    b = h * np.diag([1, 1, 0]); C11p12 = (dE(b) + dE(-b)) / (2 * h ** 2)
    g = np.zeros((3, 3)); g[0, 1] = g[1, 0] = h / 2
    C44 = (dE(g, True) + dE(-g, True)) / h ** 2
    return np.array([C11, C11p12 - C11, C44]) * 160.2177

def lattice_constant(make, pot, lo, hi):
    for _ in range(60):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if pot.energy(make(m1)) < pot.energy(make(m2)): hi = m2
        else: lo = m1
    return (lo + hi) / 2

for name, make, pot, lo, hi in [("LJ argon, fcc", fcc, LennardJones(), 5.0, 5.6), ("SW silicon, diamond", diamond, StillingerWeber(), 5.2, 5.6)]:
    a = lattice_constant(make, pot, lo, hi)
    C11, C12, C44 = cubic_constants(make, a, pot)
    print(f"{name:20s} a = {a:.4f} A  C11 = {C11:7.2f}  C12 = {C12:7.2f}  C44 = {C44:7.2f} GPa   C12/C44 = {C12 / C44:.3f}")
```

:::widget eos
:::

:::exercise Forces from the energy, and a check every potential must pass
Write `pair_energy_forces(pos, v, dv)` for a **non-periodic** cluster with pair potential $v(r)$ and derivative $v'(r)$. Return the energy and the $(n,3)$ array of forces. Then the tests compare it with central differences, the check you should run on every potential you ever write.

```python starter
import numpy as np

def pair_energy_forces(pos, v, dv):
    n = len(pos)
    E, F = 0.0, np.zeros((n, 3))
    # loop over pairs i < j; F_i = +v'(r) * (r_j - r_i)/r
    return E, F
```

```python solution
import numpy as np

def pair_energy_forces(pos, v, dv):
    n = len(pos)
    E, F = 0.0, np.zeros((n, 3))
    for i in range(n):
        for j in range(i + 1, n):
            D = pos[j] - pos[i]
            r = np.linalg.norm(D)
            E += v(r)
            f = dv(r) * D / r
            F[i] += f
            F[j] -= f
    return E, F
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
pos = np.array([[0, 0, 0], [1.1, 0, 0], [0, 1.2, 0], [0.2, 0.3, 1.1]]) + 0.05 * rng.standard_normal((4, 3))
v = lambda r: 4 * (r ** -12 - r ** -6)
dv = lambda r: 4 * (-12 * r ** -13 + 6 * r ** -7)
E, F = pair_energy_forces(pos, v, dv)
Fn = np.zeros((4, 3)); h = 1e-5
for a in range(4):
    for c in range(3):
        p = pos.copy(); p[a, c] += h; q = pos.copy(); q[a, c] -= h
        Fn[a, c] = -(pair_energy_forces(p, v, dv)[0] - pair_energy_forces(q, v, dv)[0]) / (2 * h)
check(abs(E) > 0, "the energy is not zero")
check_close(F, Fn, "forces equal minus the numerical gradient of the energy", tol=1e-4)
check_close(F.sum(0), np.zeros(3), "the total force vanishes (translation invariance)", tol=1e-9)
check_close(np.cross(pos, F).sum(0), np.zeros(3), "the total torque vanishes (rotation invariance)", tol=1e-9)
```

**Line by line.** `D` points from $i$ to $j$. If $v'(r)>0$ the pair attracts, so $i$ is pushed along $+D$. Adding the opposite force to $j$ is Newton's third law, which here is a consequence of $E$ depending only on $\mathbf r_j - \mathbf r_i$. The vanishing torque follows because $E$ depends only on the length of $D$. Module 02 turns both statements into theorems for any many-body potential.
:::

## Applicability in 2D and 3D

| | 3D bulk | 2D layers |
|---|---|---|
| PES | Defined per periodic cell in three directions | Periodic in two directions, open in the third |
| Stress label | $\sigma$ in GPa | $L_z\sigma$ in N/m |
| Minimum physics needed | Many-body terms (metals), angles (semiconductors) | Angles **and** the weak energy cost of bending out of the plane |
| Typical energy scale | Bonds, 1–8 eV | Bonds in plane; 10–60 meV/atom between layers |

The spread of energy scales is the central difficulty in 2D: one function must resolve eV-scale bonds and meV-scale interlayer sliding.

:::quiz single
A colleague fits a very flexible neural network for $v(r)$ in $E = \frac12\sum v(r_{ij})$ to DFT data for gold. What will happen for the elastic constants?
- [ ] They become exact with enough data
- [x] $C_{12} = C_{44}$ at zero pressure, whatever the data
- [ ] $C_{11} = C_{12}$
- [ ] They cannot be computed from a neural network
> The Cauchy relation follows from the *form* (a sum over pairs), not from the shape of v(r). Measured gold has C₁₂/C₄₄ near 4.
:::

:::quiz multi
Which statements about training labels are correct?
- [x] One DFT calculation on N atoms gives one energy and 3N force components
- [x] An unconverged plane-wave cutoff can leave a Pulay error in the stress
- [ ] Hellmann–Feynman forces require 3N extra self-consistent calculations
- [x] Mixing k-point densities between structures looks like noise to the model
> Forces come from one expectation value each, evaluated with the converged wavefunction.
:::

## Review quiz

:::quiz single
In the Born–Oppenheimer derivation, why can the nuclear kinetic operator acting on the electronic state usually be neglected?
- [ ] It is cancelled by the exchange energy
- [ ] Nuclei do not move
- [x] The coupling is divided by electronic gaps and carries the small factor m/M
- [ ] The electronic state does not depend on R
> The neglected terms scale with 1/M and with inverse energy separations.
:::

:::quiz multi
Which of these are first derivatives of the energy?
- [x] Stress
- [ ] Force constants
- [ ] Elastic constants
- [x] Forces
> Force constants and elastic constants are second derivatives.
:::

:::quiz single
The Pulay force appears when
- [ ] the smearing is zero
- [x] the basis set is incomplete and moves with the atoms or the cell
- [ ] the functional is a hybrid
- [ ] the nuclei are heavy
> With a complete or fixed basis the variational terms cancel exactly.
:::

:::quiz single
An EAM potential gives $C_{12}\neq C_{44}$ because
- [ ] it is fitted to DFT
- [ ] its pair term is anharmonic
- [x] the embedding function depends on the volume-like density, a many-body term
- [ ] it contains angles
> In a cubic crystal at equilibrium, F″ contributes equally to C₁₁ and C₁₂ but not to C₄₄, because shear does not change the density to first order.
:::

:::quiz multi
Which quantities need a common DFT setting across the whole training set?
- [x] k-point density
- [x] Plane-wave cutoff
- [x] Exchange-correlation functional
- [ ] Number of MPI ranks
> Different physical settings shift labels inconsistently; the parallel layout does not.
:::

## Challenge questions

1. **Error amplification.** A model has an energy error that oscillates with amplitude 1 meV on a length of 0.3 Å. Estimate the force and force-constant errors.

:::answer Answer
Model the error as $\delta\sin(x/\ell)$ with $\delta = 1$ meV and $\ell = 0.3$ Å. The force error is about $\delta/\ell\approx3$ meV/Å, which looks excellent. The force-constant error is $\delta/\ell^2\approx11$ meV/Å². For graphene's bonds (about 44 eV/Å² in our toy model) this is invisible, but the restoring forces of acoustic flexural modes near $\Gamma$ are smaller than this. The same error therefore gives imaginary ZA phonons in 2D and is harmless in most bulk crystals.
:::

2. **Why does the diamond structure escape the simple proof?** Silicon's $C_{44}$ needed relaxation of the atoms in the code.

:::answer Answer
The derivation assumed that each atom sits at an inversion centre, so that by symmetry a homogeneous strain produces no net force. In diamond the two sublattices are not inversion centres: shear produces an internal displacement (the Kleinman parameter $\zeta$), which lowers $C_{44}$. The clamped-ion constants of a pair potential still satisfy the Cauchy relation; the relaxed ones need not.
:::

**Read next.** Born and Huang, *Dynamical Theory of Crystal Lattices* (1954). Stillinger and Weber, *Phys. Rev. B* 31, 5262 (1985). Tersoff, *Phys. Rev. B* 37, 6991 (1988). Daw and Baskes, *Phys. Rev. B* 29, 6443 (1984).
