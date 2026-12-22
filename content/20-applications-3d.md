---
title: "Three-Dimensional Materials: From Equation of State to Thermal Conductivity"
part: Part V · Using Potentials in 2D and 3D
focus: ★★★ Essential
time: 7 h
summary: Validating and using a potential for bulk crystals. Elastic constants and stability criteria, lattice dynamics derived from force constants, quasi-harmonic thermal expansion, lattice thermal conductivity, defects, surfaces, alloys and phase transitions, with a table of which potential suits which 3D problem. Project - fit a potential for silicon and validate its elasticity and phonons against the reference.
---

This module is a tour of what bulk simulations need from a potential, in the order in which a new potential should be tested.

## 20.1 Equation of state and phases

Compute $E(V)$ for **every** relevant phase, also those not in the training set. The Birch–Murnaghan form follows from expanding $E$ in the Eulerian strain $f = \frac12[(V_0/V)^{2/3}-1]$ to third order:

$$E(V) = E_0+\frac{9V_0B_0}{16}\Big\{\big[(V_0/V)^{2/3}-1\big]^3B_0'+\big[(V_0/V)^{2/3}-1\big]^2\big[6-4(V_0/V)^{2/3}\big]\Big\}.$$

Check the *ordering* of phases and the common tangents, not only the minimum of one curve.

## 20.2 Elastic constants

$C_{ij} = \frac1{V_0}\frac{\partial^2E}{\partial\epsilon_i\partial\epsilon_j}$ in Voigt notation, with atoms relaxed at each strain. A cubic crystal has three: $C_{11},C_{12},C_{44}$. **Mechanical (Born) stability** requires the quadratic form to be positive. For cubic symmetry its eigenvalues are $C_{11}+2C_{12}$ (volume), $C_{11}-C_{12}$ (tetragonal shear, twice) and $C_{44}$ (three times); all must be positive. Bulk modulus $B = (C_{11}+2C_{12})/3$.

## 20.3 Phonons

Expand to second order, $E = E_0+\frac12\sum\Phi_{\alpha\beta}(l\kappa,l'\kappa')u_{l\kappa\alpha}u_{l'\kappa'\beta}$, and insert a plane wave $u_{l\kappa\alpha} = \frac{1}{\sqrt{M_\kappa}}e_{\kappa\alpha}e^{i(\mathbf q\cdot\mathbf r_{l\kappa}-\omega t)}$ in $M\ddot u = -\Phi u$:

$$\omega^2e_{\kappa\alpha} = \sum_{\kappa'\beta}D_{\kappa\alpha,\kappa'\beta}(\mathbf q)e_{\kappa'\beta},\quad D_{\kappa\alpha,\kappa'\beta}(\mathbf q) = \frac1{\sqrt{M_\kappa M_{\kappa'}}}\sum_{l'}\Phi_{\alpha\beta}(0\kappa,l'\kappa')e^{i\mathbf q\cdot(\mathbf r_{l'\kappa'}-\mathbf r_{0\kappa})}.$$

**Constraints.** Translation: $\sum_{l'\kappa'}\Phi_{\alpha\beta}(0\kappa,l'\kappa') = 0$ (**acoustic sum rule**), which gives three modes with $\omega = 0$ at $\Gamma$. A model with an invariant energy satisfies it exactly; numerical differentiation adds small violations.

In practice: finite displacements of 0.01 Å in a supercell (phonopy), one force calculation per displacement. With an MLIP the supercell can be large: choose it at least $2r_c$ (times the number of layers for message passing) in each periodic direction.

:::quiz single
An invariant-energy MLIP gives an acoustic branch with 0.5 THz at Γ. Most likely cause?
- [ ] The model breaks translation symmetry
- [x] Numerical reasons: float32, an unrelaxed structure, or a non-converged neighbour list
- [ ] The supercell is too large
- [ ] Missing dispersion
> The sum rule holds exactly for any energy that depends on relative positions. Violations come from the numerics (or from direct-force models).
:::

## 20.4 Quasi-harmonic free energy

$$F(V,T) = E(V)+\sum_{\mathbf qs}\Big[\frac{\hbar\omega_{\mathbf qs}(V)}2+k_BT\ln\big(1-e^{-\hbar\omega_{\mathbf qs}(V)/k_BT}\big)\Big].$$

Minimising over $V$ gives thermal expansion. To first order, with Grüneisen parameters $\gamma_{\mathbf qs} = -\partial\ln\omega/\partial\ln V$, $\alpha = \frac1{3B}\sum\gamma_{\mathbf qs}c_{\mathbf qs}$ ($c$ heat capacity per volume of each mode). Silicon's *negative* expansion at low temperature comes from transverse acoustic modes with $\gamma<0$: a severe test that needs accurate third derivatives.

## 20.5 Lattice thermal conductivity

In the relaxation-time form of the Boltzmann equation,

$$\kappa_{\alpha\beta} = \frac1{NV}\sum_{\mathbf qs}c_{\mathbf qs}\,v_{\mathbf qs\alpha}v_{\mathbf qs\beta}\,\tau_{\mathbf qs},$$

where $1/\tau$ comes from three-phonon scattering with matrix elements $\propto|\Phi^{(3)}|^2$. Third-order force constants need thousands of supercell calculations: with an MLIP, minutes. A systematic softening reduces both $v$ and $\tau$: early universal models underestimated $\kappa$ strongly. Off-diagonal (coherence) terms matter for glasses and complex crystals.

## 20.6 Defects, surfaces, alloys, liquids

- **Vacancy**: $E_f = E_{N-1}-\frac{N-1}NE_N$. A difference of large numbers: errors of 1 meV/atom in a 500-atom cell mean 0.5 eV if they do not cancel. Include defect cells in training.
- **Surfaces**: $\gamma = (E_{slab}-NE_{bulk})/2A$. Typical test of extrapolation to low coordination.
- **Alloys**: enumerate and shuffle; combine MD with Monte Carlo swaps. Element embeddings, or many MTP/ACE coefficients.
- **Liquids and glasses**: large variety of environments, forces of eV/Å; errors of 100–200 meV/Å are acceptable.
- **Phase transitions**: training data on both sides *and along the path*.

## 20.7 Which potential for which 3D problem?

| Problem | First choice | Alternative | Watch out |
|---|---|---|---|
| Screening $10^3$–$10^6$ crystals | Universal model with high F1 | — | Level of theory of the hull |
| Phonons and $\kappa$ of one crystal | Fine-tuned universal, MTP, ACE | NEP for Green–Kubo | Small-displacement data, conservative forces |
| Alloys with 2–5 elements | MTP, ACE, NEP, DeePMD | Fine-tuned MACE | Short-range order in the data |
| Ion diffusion in electrolytes | Fine-tuned universal, NequIP/Allegro | DeePMD | Rare events, charge state |
| $10^6$–$10^9$ atoms, shock, fracture | NEP, SNAP, ACE, DeePMD | UF3 | Short-distance repulsion |
| Ionic and polar crystals | Any + Ewald/LES | 4G-HDNNP | LO–TO, charged defects |
| Magnetic metals | mMTP, magnetic ACE, spin networks | — | Spin disorder in the data |
| Few data, high accuracy needed | GAP, equivariant networks | Delta-learning | Cost of prediction |

## Plan your project: a validated potential for silicon

Fit a linear three-body ACE-type potential to Stillinger–Weber data and compare lattice constant, elastic constants, vacancy energy and phonons with the exact reference.

**Plan before you code.** Which configurations inform $C_{44}$? Will the vacancy energy be right if no vacancy is in the training set?

:::answer Full solution with line-by-line explanation
```python
import numpy as np
from mlip import (diamond, rattle, supercell, System, StillingerWeber, power_spectrum, design_matrix, targets, ridge,
                  LinearPotential, relax, phonon_bands)
ref = StillingerWeber(); desc = lambda s, grad=True: power_spectrum(s, 4.0, 8, 3, grad=grad, n3=5); rng = np.random.default_rng(0)
def strained(k):
    e = 0.03 * np.random.default_rng(k).uniform(-1, 1, (3, 3)); return rattle(diamond().strained((e + e.T) / 2), 0.03, k)
def vacancy(s): return System(s.pos[1:], s.cell, s.pbc, mass=s.mass[1:])
bulk = [strained(k) for k in range(40)] + [rattle(diamond(5.431), 0.12, 100 + k) for k in range(20)]
vac = [rattle(vacancy(diamond(5.431)), 0.06, 200 + k) for k in range(15)]
fit = lambda S: LinearPotential(desc, ridge(design_matrix(S, desc, w_e=10), targets(S, ref, w_e=10), 1e-8))
models = {"reference": ref, "bulk data": fit(bulk), "bulk + vacancy": fit(bulk + vac)}

def lattice(p):
    a = np.linspace(5.38, 5.48, 7); c = np.polyfit(a - 5.43, [p.energy(diamond(x)) for x in a], 3); r = np.roots(np.polyder(c)).real
    return 5.43 + r[np.argmin(abs(r))]
def elastic(p, a, h=4e-3):
    s = diamond(a); V = a ** 3; E0 = p.energy(s)
    d2 = lambda e, rel: sum((relax(s.strained(x), p, 200, 1e-4)[1] if rel else p.energy(s.strained(x))) - E0 for x in (e, -e)) / V / h ** 2 * 160.22
    e = np.zeros((3, 3)); e[0, 0] = h; g = np.zeros((3, 3)); g[0, 1] = g[1, 0] = h / 2
    C11 = d2(e, False); C12 = d2(h * np.diag([1, 1, 0.]), False) / 2 - C11
    return C11, C12, d2(g, True)
print(f"{'model':16s} a0 (A)    C11   C12   C44 (GPa)   E_vac (eV)   TA(X)  TO(G) (THz)")
prim = System(np.array([[0, 0, 0], [1, 1, 1.]]) * 5.431 / 4, 5.431 / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.]]), mass=28.0855)
X = [[0, 0, 0], [0, 0, 2 * np.pi / 5.431]]
for name, p in models.items():
    a = lattice(p); C = elastic(p, a); s = diamond(a); w = phonon_bands(prim, p, 3, X)
    Ev = relax(vacancy(s), p, 200, 1e-2)[1] - 7 / 8 * p.energy(s)
    print(f"{name:16s} {a:.4f}  {C[0]:6.1f} {C[1]:5.1f} {C[2]:5.1f} {Ev:14.2f} {w[1, 0]:11.2f} {w[0, 5]:6.2f}")
```

**Descriptor.** $l\le3$ contains the exact angular dependence of the reference; the radial functions are approximate.

**Training data.** Random symmetric strains sample all elastic constants including shear with internal relaxation; rattled cells sample phonons.

**Vacancy.** The 8-atom cell with one atom removed is far from the dilute limit, but it is the same test for all three models. Compare the second and third rows: the model that has never seen a missing neighbour must extrapolate.

**Results.** With bulk data only, lattice constant, elastic constants and phonons agree with the reference to about 0.01 %, 3 % and 1 %, but the vacancy energy is 0.2 eV too low. With vacancy cells added it is right to 0.01 eV, while $C_{12}$ gets slightly worse (70 instead of 76 GPa): a small model must compromise between different environments. The lesson is general: **bulk accuracy does not imply defect accuracy**, and every addition to the training set should be followed by a re-check of the old properties.
:::

:::quiz multi
Which data help to predict $C_{44}$ and the TA phonons of a diamond-structure crystal?
- [x] Sheared cells with relaxed or rattled atoms
- [ ] Isotropically compressed perfect crystals only
- [x] Supercells with small random displacements
- [ ] The isolated-atom energy
> Isotropic volume changes keep all angles fixed, so they carry no information on angular forces.
:::

:::exercise Born stability of a cubic crystal
Write `cubic_check(C11, C12, C44)` that builds the 6×6 Voigt matrix, returns `(stable, B, smallest_eigenvalue)` using `numpy.linalg.eigvalsh`.

```python starter
import numpy as np

def cubic_check(C11, C12, C44):
    return False, 0.0, 0.0
```

```python solution
import numpy as np

def cubic_check(C11, C12, C44):
    C = np.zeros((6, 6))
    C[:3, :3] = C12
    C[range(3), range(3)] = C11
    C[range(3, 6), range(3, 6)] = C44
    w = np.linalg.eigvalsh(C)
    return bool(w[0] > 0), (C11 + 2 * C12) / 3, float(w[0])
```

```python tests
ok, B, w = cubic_check(166, 64, 80)
check(ok and abs(B - 98) < 1e-9, "silicon is stable with B = 98 GPa")
check(abs(w - 80) < 1e-9, "its softest eigenvalue is C44")
ok, B, w = cubic_check(100, 120, 60)
check(not ok and abs(w + 20) < 1e-9 and B > 0, "C11 < C12 is unstable against tetragonal shear although B > 0")
```

**Line by line.** The upper 3×3 block has eigenvalues $C_{11}+2C_{12}$ (vector (1,1,1)) and $C_{11}-C_{12}$ (twice). A positive bulk modulus is not enough: bcc metals at low temperature can fail in shear.
:::

## Review quiz

:::quiz single
A cubic crystal with $C_{11}-C_{12}<0$ is
- [ ] a liquid
- [ ] superconducting
- [x] mechanically unstable
- [ ] incompressible
> Tetragonal shear lowers the energy.
:::

:::quiz single
The acoustic sum rule follows from
- [x] translation invariance
- [ ] time reversal
- [ ] inversion symmetry
- [ ] periodic boundary conditions
> A rigid shift creates no force.
:::

:::quiz multi
An MLIP trained only on perfect and rattled bulk cells may fail for
- [x] short interatomic distances in cascades
- [x] vacancy formation energies
- [ ] the lattice constant
- [x] surface energies
> All three involve environments that are absent from the data.
:::

:::quiz single
Negative thermal expansion of silicon at low temperature comes from
- [ ] electron–phonon coupling
- [ ] zero-point energy only
- [ ] a wrong potential
- [x] modes with negative Grüneisen parameter
> Transverse acoustic modes soften on compression.
:::

:::quiz single
Which test probes third-order force constants?
- [ ] Lattice constant
- [ ] Bulk modulus
- [ ] Cohesive energy
- [x] Lattice thermal conductivity
> Three-phonon scattering rates.
:::

## Challenge questions

1. **Supercell and cutoff.** A model with $r_c = 6$ Å and two message-passing layers: which supercell is needed for exact harmonic phonons of silicon?

:::answer Answer
Displacing atom $a$ changes forces on atoms up to twice the receptive field: $\varepsilon_i$ depends on atoms within 12 Å of $i$; atoms $a$ and $b$ both within 12 Å of the same $i$ interact, so force constants extend to 24 Å. To avoid overlap of images the supercell should exceed 48 Å, 9 cubic cells. In practice force constants beyond 6–8 Å are tiny and a 4×4×4 cubic cell is converged for most purposes.
:::

2. **Why can MLIPs find κ within 10 % although forces have an error of 3 %?**

:::answer Answer
Force errors on random displacements average out when force constants are fitted or when the current is integrated; the relevant quantity is the systematic error in $\Phi^{(2)}$ and $\Phi^{(3)}$. $\kappa\propto v^2\tau\sim\Phi^{(2)}\cdot|\Phi^{(3)}|^{-2}\cdots$, so a relative error $\delta$ in both enters a few times: 3 % becomes about 10 %.
:::

**Read next.** Bartók et al., "Machine learning a general-purpose interatomic potential for silicon", *Phys. Rev. X* 8, 041048 (2018). Zuo et al., "Performance and cost assessment of MLIPs", *J. Phys. Chem. A* 124, 731 (2020). Togo and Tanaka, *Scr. Mater.* 108, 1 (2015). Póta et al., "Thermal conductivity predictions with foundation atomistic models", arXiv:2408.00755.
