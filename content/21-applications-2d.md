---
title: "Two-Dimensional Materials: Bending, Ripples, Layers and Moiré"
part: Part V · Using Potentials in 2D and 3D
focus: ★★★ Essential
time: 8 h
summary: Why layers are harder than bulk. The quadratic flexural phonon derived from plate theory and from a lattice, the rotational sum rules that a potential must satisfy, thermal ripples and stiffening, 2D elasticity in N/m, thermal conductivity, interlayer energies and moiré cells, substrates and Janus layers, and a complete recipe for training data. Project - fit a potential for a honeycomb sheet and see how the training set decides about imaginary modes.
---

A monolayer has stiff bonds in the plane and almost no resistance to bending. This separation of energy scales, 44 eV/Å² against 1.5 eV of bending rigidity, controls everything in this module.

## 21.1 Elasticity of a sheet

Energy per area for in-plane strain $u_{\alpha\beta}$ and height $h(x,y)$:

$$\frac EA = \frac\lambda2u_{\alpha\alpha}^2+\mu u_{\alpha\beta}^2+\frac{\kappa_b}2(\nabla^2h)^2,\qquad u_{\alpha\beta} = \frac12\big(\partial_\alpha u_\beta+\partial_\beta u_\alpha+\partial_\alpha h\,\partial_\beta h\big).$$

2D constants have units of N/m (or eV/Å²): $C_{11} = \lambda+2\mu$, $C_{12} = \lambda$, Young's modulus $Y_{2D} = (C_{11}^2-C_{12}^2)/C_{11}$, Poisson ratio $\nu = C_{12}/C_{11}$. Graphene: $Y_{2D}\approx340$ N/m, $\kappa_b\approx1.4$–1.6 eV. Divide by a thickness only for comparison with bulk. Isotropy in the plane holds for hexagonal lattices; rectangular lattices (phosphorene, SnSe) have $C_{11}\neq C_{22}$.

## 21.2 The flexural (ZA) phonon

**Continuum.** The Lagrangian per area $\frac\rho2\dot h^2-\frac{\kappa_b}2(\nabla^2h)^2$ gives $\rho\ddot h = -\kappa_b\nabla^4h$. A plane wave yields

$$\boxed{\;\omega_{ZA} = \sqrt{\frac{\kappa_b}\rho}\;q^2\;}$$

Under tension $\sigma$ (N/m) a term $\frac\sigma2|\nabla h|^2$ is added: $\rho\omega^2 = \sigma q^2+\kappa_bq^4$. Tension makes the branch linear at small $q$; **compression makes it imaginary** for $q<\sqrt{|\sigma|/\kappa_b}$: the sheet buckles. A lattice constant that is 0.1 % too small gives a compressive stress of $2B_{2D}\cdot0.001\approx0.4$ N/m $= 0.025$ eV/Å², imaginary modes for $q<0.13$ Å⁻¹. *Most imaginary ZA modes reported with MLIPs come from an unrelaxed lattice constant.*

:::widget zaphonon
:::

**From the lattice.** For the course's model `GrapheneToy`, $E_{bend} = \frac K2\sum_i|\sum_j\mathbf r_{ij}|^2$. For slowly varying $h$, expand to second order in the bond vectors $\boldsymbol\delta_j$ (length $d$):

$$\sum_{j=1}^3(h_j-h_i) = \sum_j\Big[\boldsymbol\delta_j\cdot\nabla h+\tfrac12(\boldsymbol\delta_j\cdot\nabla)^2h\Big] = 0+\tfrac34d^2\nabla^2h ,$$

using $\sum_j\boldsymbol\delta_j = 0$ and $\sum_j\delta_j^\alpha\delta_j^\beta = \frac32d^2\delta_{\alpha\beta}$. Each atom contributes $\frac K2\cdot\frac9{16}d^4(\nabla^2h)^2$ and occupies an area $\frac{3\sqrt3}4d^2$. Hence

$$\kappa_b = \frac{\frac9{16}Kd^4}{\frac{3\sqrt3}4d^2} = \frac{\sqrt3}4Kd^2 = 0.873\ \text{Å}^2\times K\quad(d = 1.42\ \text{Å}).$$

With $K = 1.72$ eV/Å², $\kappa_b = 1.50$ eV.

```python
import numpy as np
from mlip import graphene, GrapheneToy, phonon_bands, THZ
pot, a = GrapheneToy(), 2.46; rho = 2 * 12.011 / (a * a * np.sqrt(3) / 2); kb = np.sqrt(3) / 4 * pot.K * pot.r0 ** 2
q = np.array([0.05, 0.1, 0.2, 0.4]); Q = np.column_stack([q, 0 * q, 0 * q])
print("q (1/A)      lattice ZA (THz)   plate theory (THz)")
for x, w in zip(q, phonon_bands(graphene(), pot, (6, 6, 1), Q)[:, 0]): print(f"{x:6.2f} {w:18.4f} {np.sqrt(kb / rho) * x * x * THZ:18.4f}")
print("same sheet with the lattice constant changed:")
for e in (-0.002, 0.0, 0.002):
    print(f"  strain {100 * e:+.1f} %: lowest frequency at q = 0.05: {phonon_bands(graphene(a * (1 + e)), pot, (6, 6, 1), Q[:1])[0, 0]:+.3f} THz")
```

:::quiz single
Your MLIP gives small imaginary ZA frequencies near Γ for a relaxed DFT structure. What do you check first?
- [ ] The number of k-points
- [x] Whether the structure was relaxed (cell and atoms) with the MLIP itself
- [ ] The mass of the atoms
- [ ] The LO–TO splitting
> A mismatch of 0.1 % between the DFT and MLIP lattice constants puts the sheet under compression, which makes long-wavelength flexural modes imaginary even for a perfect potential.
:::

## 21.3 Rotational invariance and why ω ∝ q²

Why is there no linear term in $q$ for a free sheet? Consider the rigid rotation about the $y$ axis: $h = \theta x$, uniform slope, no energy change. A linear dispersion would come from a term $|\nabla h|^2$, which costs energy for a uniform slope. **Rotation invariance forbids it.** In terms of force constants, the **Born–Huang conditions** for a flat sheet at zero stress read

$$\sum_{l'\kappa'}\Phi_{zz}(0\kappa,l'\kappa')\,(x_{l'\kappa'}-x_{0\kappa}) = 0,\qquad\sum_{\kappa}\sum_{l'\kappa'}\Phi_{zz}(0\kappa,l'\kappa')\,(\mathbf r_{l'\kappa'}-\mathbf r_{0\kappa})_\alpha(\mathbf r_{l'\kappa'}-\mathbf r_{0\kappa})_\beta = 0 .$$

*Derivation*: the first says that an infinitesimal rotation $u_z = \theta x$ gives no force. The second is Huang's condition of vanishing stress, equivalent to $\omega_{ZA}^2$ having no $q^2$ term: expand $D_{zz}(\mathbf q)$ to second order.

**For an MLIP**: any model with an exactly rotation-invariant energy satisfies them automatically at its own equilibrium. Direct-force models, unconstrained models, force constants from DFT with a truncated range, and force constants fitted without constraints do **not**. For the latter use the corrections in phonopy/hiphive.

## 21.4 Thermal ripples and anharmonicity

Equipartition for each mode, $\frac A2\kappa_bq^4\langle|h_q|^2\rangle = \frac12k_BT$:

$$\langle h^2\rangle = \sum_{\mathbf q}\frac{k_BT}{A\kappa_bq^4}\approx\frac{k_BT}{2\pi\kappa_b}\int_{2\pi/L}\frac{dq}{q^3}\sim\frac{k_BT}{16\pi^3\kappa_b}L^2 .$$

Harmonic ripples grow in proportion to $L$: the membrane would crumple. The coupling $\frac12\partial_\alpha h\partial_\beta h$ in $u_{\alpha\beta}$ prevents it: bending with non-zero Gaussian curvature needs stretching. Self-consistently the rigidity grows, $\kappa_b(q)\sim q^{-\eta}$ with $\eta\approx0.8$, below $q^*\approx\sqrt{3k_BTY/16\pi\kappa_b^2}\approx0.12$ Å⁻¹ for graphene at 300 K.

**Consequences.** (1) Phonons near $\Gamma$ are strongly anharmonic; harmonic values are only the starting point. (2) Graphene contracts on heating: ripples pull the edges in. An MLIP must reproduce the coupling between bending and stretching: train on bent sheets *with* bond-length variations. (3) Cells must be larger than $2\pi/q^*\approx50$ Å.

:::exercise Bending rigidity from a rolled sheet
For a tube of radius $R$, the energy per atom relative to the flat sheet is $\kappa_bA_{at}/2R^2$, with $A_{at}$ the area per atom. Write `bending_rigidity(R, dE, A_at)` fitting $\Delta E = c/R^2$ by least squares (one parameter) and returning $\kappa_b$. The tests build zigzag tubes.

```python starter
import numpy as np

def bending_rigidity(R, dE, A_at):
    return 0.0
```

```python solution
import numpy as np

def bending_rigidity(R, dE, A_at):
    x = 1 / np.asarray(R, float) ** 2
    c = np.sum(x * np.asarray(dE, float)) / np.sum(x * x)
    return 2 * c / A_at
```

```python tests
import numpy as np
from mlip import System, GrapheneToy, relax
pot, a = GrapheneToy(), 2.46; d = pot.r0
def tube(n):
    """Zigzag (n, 0) tube: roll a rectangular strip of circumference n a, axis along z."""
    R = n * a / (2 * np.pi); base = np.array([[0, 0], [a / 2, d / 2], [a / 2, 1.5 * d], [0, 2 * d]])
    xy = np.vstack([base + [k * a, 0] for k in range(n)]); t = xy[:, 0] / R
    return System(np.column_stack([R * np.cos(t), R * np.sin(t), xy[:, 1]]), np.diag([80, 80, 3 * d]), (0, 0, 1)), R
flat = -1.5 * pot.D
R, dE = [], []
for n in (12, 16, 20, 26):
    s, r = tube(n); R.append(r); dE.append(relax(s, pot, 300, 1e-4)[1] / len(s) - flat)
k = bending_rigidity(R, dE, a * a * np.sqrt(3) / 4)
check(abs(k - 0.873 * pot.K) < 0.12, f"tubes give kappa = {k:.2f} eV, plate theory {0.873 * pot.K:.2f} eV")
check_close(bending_rigidity([5, 10], [0.04, 0.01], 2.0), 1.0, "exact for E = 1/R^2", tol=1e-9)
```

**Line by line.** For a cylinder $\nabla^2h$ becomes the curvature $1/R$, so the energy per area is $\kappa_b/2R^2$. This is also the best way to obtain $\kappa_b$ from DFT and an excellent kind of *training data* for bending.
:::

## 21.5 Thermal conductivity

In a flat one-atom-thick sheet, reflection $z\to-z$ forbids three-phonon processes with an odd number of flexural phonons (in $\Phi^{(3)}$, terms with one or three $z$ indices vanish). ZA modes therefore have long lifetimes and carry a large part of the heat in graphene ($\kappa\approx3000$ W/mK at 300 K, with thickness 3.35 Å). Four-phonon scattering is unusually important because of the large ZA population. Buckled layers (silicene), MX₂ and Janus layers break the selection rule and have much lower $\kappa$. For MLIPs: a small violation of the mirror symmetry in an unconstrained model opens forbidden channels and lowers $\kappa$.

## 21.6 Layers: interlayer energy, sliding and moiré

| Quantity | Typical size | Needed accuracy |
|---|---|---|
| Interlayer binding | 20–60 meV/atom | 2 meV/atom |
| Stacking difference (AA–AB graphene) | ~10–20 meV per atom of the bilayer cell | 0.5 meV/atom |
| Sliding barrier AB–SP | ~2 meV/atom | 0.2 meV/atom |

The errors of a general model (5–20 meV/atom) are too large. **Strategy**: subtract an accurate monolayer model and learn the interlayer part separately, $E = \sum_lE_{mono}^{(l)}+E_{inter}$, with $E_{inter}$ trained on the *difference* $E_{bilayer}-E_{layer1}-E_{layer2}$ from the same DFT cell. Kolmogorov–Crespi and anisotropic interlayer potentials (ILP) are physically based alternatives.

**Moiré cells.** For twist angle $\theta$ the moiré period follows from the difference of two reciprocal vectors of length $G$, $|\Delta\mathbf G| = 2G\sin(\theta/2)$:

$$L = \frac a{2\sin(\theta/2)}.$$

At 1.1° for graphene, $L = 128$ Å and $N = 4(L/a)^2\approx11\,000$ atoms; for a hetero-bilayer with lattice mismatch $\delta$, $L = \frac{(1+\delta)a}{\sqrt{2(1+\delta)(1-\cos\theta)+\delta^2}}$. **Train on small cells**: all local environments of a moiré pattern are locally a shifted bilayer. A set of 9×9 rigid shifts at 5–7 interlayer distances, plus rattled frames and one or two large-angle commensurate cells (21.8°, 13.2°, 9.4°) for validation, is enough.

:::widget moire
:::

:::quiz multi
Which training data help for twisted bilayer MoS₂ at 2°?
- [x] Rigidly shifted aligned bilayers on a grid of shifts
- [x] The same at several interlayer distances
- [ ] Only the AB-stacked ground state at 300 K
- [x] A commensurate 21.8° cell as a test
> At small twist the local structure is a slowly varying shift. The ground-state trajectory never visits AA-like regions.
:::

## 21.7 Janus layers, substrates, strain, edges and defects

- **Janus (MoSSe) and ferroelectric layers**: dipole $\perp$ plane. DFT with dipole correction; long-range model for stacks (Module 16). The layers prefer to curl: include bent sheets with both signs of curvature.
- **Substrate or metal contact** (Ni/MoS₂, WSe₂/Ni): strained coincidence cells. Include separation curves $E(d)$, different registries, and the clean surfaces; dispersion on.
- **Strength**: uniaxial strain up to failure along two directions, with rattling, else the MLIP delays or anticipates fracture.
- **Edges, grain boundaries (5–7 rings), vacancies**: explicit cells.
- **Magnetism, CDW** (NbSe₂, VS₂, kagome layers): the energy gain of a charge-density wave is a few meV per cell and depends on electronic temperature. Train at the electronic smearing you need, in supercells commensurate with the CDW.

## 21.8 A data recipe for a new monolayer

| Block | Structures | Purpose |
|---|---|---|
| Primitive cell, biaxial −4…+6 %, uniaxial, shear | 40 | Elasticity |
| 4×4 cell rattled 0.02–0.05 Å | 40 | Phonons |
| AIMD or MLIP-MD at 100, 300, 600, 1000 K, decorrelated, at 2–3 lattice constants | 150 | Anharmonicity |
| **Rippled**: $h = h_0\sin(qx)$, $h_0 = 0.2$–1 Å, two directions; tubes | 40 | Bending rigidity, ZA |
| Bilayer: shifts × distances | 60 | Interlayer |
| Vacancies, edges, adsorbates as needed | 50 | Transferability |
| Isolated atoms | 1 per element | Reference |

DFT settings: $L_z\ge20$ Å; k-points (n, n, 1) with constant density; `EDIFF` $\le10^{-6}$ eV; `IVDW` or vdW-DF consistently; `IDIPOL = 3, LDIPOL = .TRUE.` for polar layers.

## Plan your project: the training set decides

Fit the same linear model to a honeycomb sheet twice, first with flat configurations only (atoms displaced only in the plane), then with rippled ones added, and compute the ZA branch.

**Plan before you code.** What does a model know about out-of-plane force constants when it has never seen $z\neq0$?

:::answer Full solution with line-by-line explanation
```python
import numpy as np
from mlip import graphene, GrapheneToy, power_spectrum, design_matrix, targets, ridge, LinearPotential, phonon_bands, rmse, supercell
ref = GrapheneToy(); desc = lambda s, grad=True: power_spectrum(s, 3.4, 6, 4, grad=grad, n3=4)
def frame(k, flat):
    r = np.random.default_rng(k); s = graphene(2.46 * (1 + 0.02 * r.uniform(-1, 1)), (3, 2, 1)); u = 0.04 * r.standard_normal(s.pos.shape)
    if flat: u[:, 2] = 0
    else:
        b = 2 * np.pi * np.linalg.inv(s.cell).T; m = [(1, 0), (0, 1), (1, -1)][k % 3]; q = m[0] * b[0] + m[1] * b[1]
        u[:, 2] += r.uniform(0.05, 0.4) * np.sin(s.pos @ q + r.uniform(0, 6))
    return s.copy(pos=s.pos + u)
flat, ripple, test = [frame(k, True) for k in range(40)], [frame(100 + k, False) for k in range(40)], [frame(900 + k, False) for k in range(15)]
fit = lambda S: LinearPotential(desc, ridge(design_matrix(S, desc, w_e=10), targets(S, ref, w_e=10), 1e-9))
models = {"reference": ref, "flat data only": fit(flat), "flat + rippled": fit(flat + ripple)}
def lattice(p):
    a = np.linspace(2.44, 2.48, 9); c = np.polyfit(a - 2.46, [p.energy(graphene(x)) for x in a], 3); r = np.roots(np.polyder(c)).real; return 2.46 + r[np.argmin(abs(r))]
K = 4 * np.pi / 3 / 2.46; q = np.array([0.1, 0.25, 0.5, 1.0]) * K; Q = np.column_stack([q, 0 * q, 0 * q])
F = np.concatenate([ref.compute(s)[1] for s in test]); rho = 2 * 12.011 / (2.46 ** 2 * np.sqrt(3) / 2)
print(f"{'model':16s} a0 (A)   force RMSE xy, z (meV/A)   lowest branch at q/K = 0.1, 0.25, 0.5, 1 (THz)")
for name, p in models.items():
    a = lattice(p); d = np.concatenate([p.compute(s)[1] for s in test]) - F; w = phonon_bands(graphene(a), p, (6, 6, 1), Q)[:, 0]
    print(f"{name:16s} {a:.4f} {1000 * rmse(d[:, :2], 0):10.0f} {1000 * rmse(d[:, 2], 0):8.0f}         ", "  ".join(f"{x:+7.2f}" for x in w))
print(f"spread of test forces: xy {1000 * F[:, :2].std():.0f}, z {1000 * F[:, 2].std():.0f} meV/A.  Negative = imaginary mode.")
```

**Frames.** Flat frames have only in-plane noise; rippled ones add a sine wave commensurate with the cell.

**Lattice constant.** Each model is relaxed with *its own* energy before the phonon calculation, otherwise residual stress would dominate the ZA branch.

**Results.** The flat model has the exact lattice constant, yet its lowest branch is imaginary everywhere (about 20i THz) and its out-of-plane forces are useless: nothing in its data determined $\Phi_{zz}$. Forty rippled cells reduce the $z$ force error from 3.9 to 0.06 eV/Å and give the ZA branch within about 4 % over the whole zone. If a test set contained only flat sheets, the first model would have looked excellent.
:::

## 21.9 Which potential for which 2D problem?

| Problem | First choice | Why |
|---|---|---|
| New monolayer, quick look | eSEN/UMA-type, MACE-MPA or MatterSim, conservative | No training; check the ZA branch |
| Phonons, expansion | Fine-tuned MACE/NequIP, MTP, GAP | Data-efficient, exactly invariant |
| Thermal conductivity | NEP, MTP | Size and time; correct heat current |
| Moiré, $>10^4$ atoms | NEP, Allegro, ACE, DeePMD + interlayer term | Strictly local, fast |
| Ferroelectric/Janus stacks | LES- or Ewald-augmented models | Dipoles |
| 2D magnets | Spin-dependent models | Spin input |
| Metal contacts | Fine-tuned universal model + D3 | Many elements, interfaces |

## Review quiz

:::quiz single
The bending rigidity has the unit of
- [ ] energy per area
- [x] energy
- [ ] pressure
- [ ] force
> κ_b(∇²h)² is energy per area with ∇²h in 1/length.
:::

:::quiz single
Tension changes the ZA dispersion at small q from quadratic to
- [ ] imaginary
- [ ] cubic
- [ ] constant
- [x] linear
> ρω² = σq² + κ_b q⁴.
:::

:::quiz multi
Exact rotation invariance of the energy guarantees for a relaxed sheet
- [x] the Born–Huang conditions
- [ ] the correct Dirac velocity
- [ ] the correct value of the bending rigidity
- [x] no linear term in the ZA dispersion
> Symmetry fixes the form of the dispersion, data fix the coefficient.
:::

:::quiz single
The moiré period of graphene at 1.1° is about
- [ ] 50 nm
- [ ] 0.25 nm
- [x] 13 nm
- [ ] 2.5 nm
> a/(2 sin(θ/2)) = 128 Å.
:::

:::quiz single
In graphene, ZA phonons conduct much heat because
- [ ] they are optical
- [ ] they have the highest velocity
- [ ] carbon is heavy
- [x] mirror symmetry forbids scattering processes with an odd number of flexural phonons
> The selection rule fails for buckled and Janus layers.
:::

## Challenge questions

1. **Compression from a wrong lattice constant.** Derive the critical wave vector below which modes are imaginary, for biaxial strain $\epsilon<0$.

:::answer Answer
The stress is $\sigma = 2B_{2D}\epsilon$ with $B_{2D} = (C_{11}+C_{12})/2$. From $\rho\omega^2 = \sigma q^2+\kappa_bq^4<0$: $q_c = \sqrt{2B_{2D}|\epsilon|/\kappa_b}$. For graphene, $B_{2D}\approx200$ N/m = 12.5 eV/Å², $\epsilon = -10^{-3}$: $q_c = \sqrt{0.025/1.5} = 0.13$ Å⁻¹, 8 % of the distance from $\Gamma$ to K, clearly visible in a dispersion plot.
:::

2. **Mirror symmetry.** Why must $\partial^3E/\partial z\partial x\partial x$ vanish for graphene but not for MoSSe?

:::answer Answer
The mirror $z\to-z$ maps the flat sheet onto itself and changes the sign of $u_z$, so any energy term with an odd number of $u_z$ factors must vanish. MoSSe has S on one side and Se on the other: there is no such mirror, and terms with one or three $u_z$ are allowed. They provide additional scattering of flexural phonons and a spontaneous curvature.
:::

**Read next.** Nelson, Piran and Weinberg, *Statistical Mechanics of Membranes and Surfaces*. Lindsay, Broido and Mingo, *Phys. Rev. B* 82, 115427 (2010). Fasolino, Los and Katsnelson, *Nature Mater.* 6, 858 (2007). Mortazavi, "Universal machine learning potentials for two-dimensional materials mechanics and phonons" (November 2026). Croy, *J. Phys. Mater.* 3, 02LT03 (2020). Uni2D: arXiv:2506.07043.
