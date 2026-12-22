---
title: "Symmetry, Locality and Body Order"
part: Part I · Foundations
focus: ★★★ Essential
time: 6 h
summary: The rules every potential must obey. Conservation laws derived from invariance, the decomposition into atomic energies, the many-body expansion, forces and virials for an arbitrary many-body model, smooth cutoffs, and periodic neighbour lists for bulk, layers and molecules.
---

All MLIPs share a skeleton: neighbour list, local environments, a symmetric representation, a regression, a sum over atoms, and forces by differentiation. This module derives the skeleton. The rest of the course fills in the representation and the regression.

## 2.1 Four exact constraints

For any rotation or reflection $Q\in O(3)$, translation $\mathbf t$ and permutation $\pi$ of identical atoms:

$$E(\{Q\mathbf r_i + \mathbf t\}) = E(\{\mathbf r_i\}),\qquad E(\{\mathbf r_{\pi(i)}\}) = E(\{\mathbf r_i\}).$$

**Translation gives momentum conservation.** Differentiate $E(\{\mathbf r_i+\mathbf t\}) = E$ with respect to $\mathbf t$ at $\mathbf t=0$: $\sum_i\nabla_iE = 0$, that is $\sum_i\mathbf F_i = 0$.

**Rotation gives angular-momentum conservation.** For an infinitesimal rotation $\delta\mathbf r_i = \boldsymbol\omega\times\mathbf r_i$,

$$0 = \delta E = \sum_i\nabla_iE\cdot(\boldsymbol\omega\times\mathbf r_i) = -\boldsymbol\omega\cdot\sum_i\mathbf r_i\times\mathbf F_i\quad\Rightarrow\quad\sum_i\mathbf r_i\times\mathbf F_i = 0 .$$

**Forces are equivariant.** Differentiate $E(Q\mathbf r) = E(\mathbf r)$ using the chain rule: $Q^T(\nabla E)(Q\mathbf r) = \nabla E(\mathbf r)$, hence $\mathbf F(Q\mathbf r) = Q\,\mathbf F(\mathbf r)$. An invariant energy automatically produces forces that rotate with the crystal.

**Energy conservation.** If $\mathbf F = -\nabla E$ then $\frac{d}{dt}\big(\frac12\sum M\dot r^2 + E\big) = \sum\dot{\mathbf r}\cdot(M\ddot{\mathbf r} - \mathbf F) = 0$. A model that predicts forces directly, not as a gradient, loses this guarantee (Module 14).

:::widget invariants
:::

:::quiz single
A network predicts an exactly rotation-invariant energy. What about its forces, computed as −∇E?
- [ ] They are also invariant
- [x] They rotate with the structure: F(QR) = Q F(R)
- [ ] Nothing can be said without testing
- [ ] They are zero
> The chain rule turns invariance of E into equivariance of its gradient. No equivariant layers are needed for this.
:::

## 2.2 Locality: the energy as a sum over atoms

A PES of $3N$ variables cannot be tabulated. The decisive step is

$$\boxed{\;E = \sum_{i=1}^N\varepsilon(\mathcal N_i),\qquad\mathcal N_i = \{(\mathbf r_{ij}, Z_j): r_{ij}<r_c\}\;}$$

**Physical basis.** In a large class of systems the one-electron density matrix decays: $\rho(\mathbf r,\mathbf r')\sim e^{-\gamma|\mathbf r-\mathbf r'|}$ in insulators and in metals at finite electronic temperature, and as a power law in metals at $T=0$. Kohn called this *nearsightedness*: at fixed chemical potential, a distant change in the external potential has a small effect on the local density. Electrostatics between charges is **not** included in this statement, which is why ionic systems and polar layers need special treatment (Module 16).

**Consequences.** (a) Cost linear in $N$. (b) Training on small cells and running on millions of atoms. (c) Size extensivity: two distant fragments have $E_{AB} = E_A + E_B$ exactly. (d) The atomic energies $\varepsilon_i$ are *not* unique: adding $g_{ij} = -g_{ji}$ to $\varepsilon_i$ leaves $E$ unchanged, so per-atom energies are not observables.

**Testing locality with DFT.** Fix all atoms within radius $R$ of atom $i$, randomise the others, and measure the scatter of $\mathbf F_i$. This scatter is a lower bound for the force error of any model with cutoff $R$.

## 2.3 The many-body expansion and body order

Any symmetric function of the neighbours can be written

$$\varepsilon_i = v_1 + \sum_jv_2(\mathbf r_{ij}) + \sum_{j<k}v_3(\mathbf r_{ij},\mathbf r_{ik}) + \sum_{j<k<l}v_4(\mathbf r_{ij},\mathbf r_{ik},\mathbf r_{il}) + \dots$$

**Derivation.** Define $v_1 = \varepsilon(\emptyset)$, $v_2(j) = \varepsilon(\{j\}) - v_1$, $v_3(j,k) = \varepsilon(\{j,k\}) - v_2(j) - v_2(k) - v_1$ and, in general, by inclusion–exclusion over subsets,

$$v_{\nu+1}(S) = \sum_{T\subseteq S}(-1)^{|S|-|T|}\,\varepsilon(T),\qquad|S| = \nu .$$

Summing $v$ over all subsets of the neighbours returns $\varepsilon$ exactly (Möbius inversion), so the expansion is an identity, not an approximation. Truncating it is the approximation. A term involving the centre and $\nu$ neighbours has **body order** $\nu+1$ (correlation order $\nu$).

The direct cost of order $\nu$ is $\binom{n}{\nu}$ for $n$ neighbours: with $n = 60$ there are 1770 pairs, 34 220 triples and 487 635 quadruples. Module 08 shows how the *density trick* evaluates all of these at a cost linear in $n$.

| Body order | Sees | Models |
|---|---|---|
| 2 | Distances | LJ, Morse; UF2 |
| 3 | Distances and angles | SW, ACSF, SOAP power spectrum, NEP, UF3 |
| 4 | Dihedral-type information | SNAP bispectrum, ACE ν = 3 |
| 5 and more | Higher correlations | MTP, ACE, MACE |
| Formally unlimited | Through nonlinear functions | EAM embedding, neural networks, GAP with ζ > 1 |

:::quiz multi
Which statements about the atomic energies $\varepsilon_i$ in $E=\sum_i\varepsilon_i$ are correct?
- [x] They are not uniquely defined by total energies and forces
- [x] The decomposition makes the cost linear in the number of atoms
- [ ] They can be measured by photoemission
- [ ] DFT gives their exact values
> Only E and its derivatives are physical. Two well-trained models may partition the same total energy quite differently.
:::

## 2.4 Forces and virial of an arbitrary local model

Let $\mathbf g_{ij} = \partial E/\partial\mathbf r_{ij}$ be the derivative with respect to each **directed** neighbour vector $\mathbf r_{ij} = \mathbf r_j - \mathbf r_i$. By the chain rule, atom $k$ enters as a centre and as a neighbour:

$$\mathbf F_k = -\frac{\partial E}{\partial\mathbf r_k} = \sum_j\mathbf g_{kj} - \sum_i\mathbf g_{ik} .$$

Reading: $+\mathbf g_{kj}$ because $\partial\mathbf r_{kj}/\partial\mathbf r_k = -1$, and $-\mathbf g_{ik}$ because $\partial\mathbf r_{ik}/\partial\mathbf r_k = +1$. Summing over $k$ gives zero identically. The virial is $\Xi_{\alpha\beta} = -\sum_{ij}g_{ij}^\alpha r_{ij}^\beta$ and $\sigma = -\Xi/V$.

This formula is used by every code in this course, from Lennard-Jones to MACE. The network's only job is to supply $\mathbf g_{ij}$, by hand-written derivatives or by automatic differentiation.

:::exercise Forces and virial from pair gradients
Write `assemble(i, j, D, g, n)` that takes directed neighbour pairs `i`, `j`, vectors `D` ($\mathbf r_j-\mathbf r_i$) and gradients `g` ($\partial E/\partial\mathbf r_{ij}$) and returns the forces `(n, 3)` and the virial $\Xi$ `(3, 3)`. Use `np.add.at`.

```python starter
import numpy as np

def assemble(i, j, D, g, n):
    F = np.zeros((n, 3))
    return F, np.zeros((3, 3))
```

```python solution
import numpy as np

def assemble(i, j, D, g, n):
    F = np.zeros((n, 3))
    np.add.at(F, i, g)
    np.add.at(F, j, -g)
    return F, -g.T @ D
```

```python tests
import numpy as np
from mlip import graphene, rattle, neighbors, numerical_forces, stress
s = rattle(graphene(n=2), 0.05, seed=1)
rc = 3.0
class Embedded:                       # E = sum_i -sqrt(rho_i): a many-body (EAM-like) energy
    def rho(self, s):
        i, j, D, d = neighbors(s, rc)
        rho = np.zeros(len(s)); np.add.at(rho, i, (1 - d / rc) ** 3)
        return i, j, D, d, rho
    def energy(self, s): return -np.sqrt(self.rho(s)[4]).sum()
pot = Embedded()
i, j, D, d, rho = pot.rho(s)
g = (-0.5 / np.sqrt(rho[i]) * 3 * (1 - d / rc) ** 2 * (-1 / rc) / d)[:, None] * D
F, W = assemble(i, j, D, g, len(s))
check_close(F, numerical_forces(pot.energy, s), "forces of a many-body energy agree with finite differences", tol=1e-6)
check_close(F.sum(0), np.zeros(3), "total force is zero", tol=1e-10)
V = abs(np.linalg.det(s.cell))
check_close((-W / V)[:2, :2], stress(s, pot)[:2, :2], "in-plane stress from the virial agrees with strain derivatives", tol=1e-6)
```

**Line by line.** `np.add.at` accumulates repeated indices, which plain `F[i] += g` would silently ignore. The test energy has an environment-dependent bond strength $1/\sqrt{\rho_i}$, so $\mathbf g_{ij}\neq-\mathbf g_{ji}$: Newton's third law does not hold pair by pair, but momentum is still conserved.
:::

## 2.5 Cutoff functions

If an atom crosses $r_c$ and its contribution jumps, the energy is discontinuous and MD gains or loses energy at each crossing. We need $f_c(r_c) = 0$, $f_c'(r_c) = 0$, and $f_c''(r_c) = 0$ for continuous phonons.

- **Cosine**: $f_c = \frac12[1+\cos(\pi r/r_c)]$. Here $f_c(r_c) = f_c'(r_c) = 0$ but $f_c''(r_c) = \frac{\pi^2}{2r_c^2}\neq0$: force constants jump.
- **Polynomial envelope**: seek $u(x) = 1 + ax^p + bx^{p+1} + cx^{p+2}$ with $u(1) = u'(1) = u''(1) = 0$:

$$\begin{aligned}1+a+b+c &= 0\\ pa+(p+1)b+(p+2)c &= 0\\ p(p-1)a+(p+1)pb+(p+2)(p+1)c &= 0\end{aligned}\quad\Rightarrow\quad\begin{aligned}a &= -\tfrac{(p+1)(p+2)}2\\ b &= p(p+2)\\ c &= -\tfrac{p(p+1)}2\end{aligned}$$

This is the envelope of DimeNet, NequIP and MACE, usually with $p = 5$ or 6.

:::widget cutoffs
:::

:::exercise Derive and test the polynomial envelope
Write `envelope(r, rc, p)` returning $u(r/r_c)$ inside the cutoff and 0 outside, with the coefficients **solved from the 3×3 linear system**, not typed in.

```python starter
import numpy as np

def envelope(r, rc, p=6):
    r = np.asarray(r, dtype=float)
    return np.where(r < rc, 1.0, 0.0)
```

```python solution
import numpy as np

def envelope(r, rc, p=6):
    x = np.asarray(r, dtype=float) / rc
    M = np.array([[1, 1, 1], [p, p + 1, p + 2], [p * (p - 1), (p + 1) * p, (p + 2) * (p + 1)]], dtype=float)
    a, b, c = np.linalg.solve(M, [-1.0, 0.0, 0.0])
    return np.where(x < 1, 1 + a * x ** p + b * x ** (p + 1) + c * x ** (p + 2), 0.0)
```

```python tests
import numpy as np
from mlip import poly_cutoff
r = np.linspace(0.01, 6.5, 200)
check_close(envelope(r, 5.0, 6), poly_cutoff(r, 5.0, 6), "matches the closed form for p = 6", tol=1e-9)
h = 1e-3; f = lambda x: float(envelope(x, 5.0, 6))
check(abs((f(5 - h) - f(5 - 2 * h)) / h) < 1e-4, "first derivative vanishes at the cutoff")
check(abs((f(5 - h) - 2 * f(5 - 2 * h) + f(5 - 3 * h)) / h ** 2) < 0.05, "second derivative vanishes at the cutoff")
check(envelope(0.0, 5.0, 6) == 1.0, "equals one at the origin")
```

**Line by line.** The rows of `M` are the conditions on $u$, $u'$ and $u''$ at $x=1$; the constant 1 moves to the right-hand side of the first row only. Larger $p$ keeps the envelope close to 1 for longer and then drops more steeply.
:::

## 2.6 Neighbour lists with periodic boundaries

For lattice vectors $\mathbf a_1,\mathbf a_2,\mathbf a_3$, the neighbours of $i$ are all $(j,\mathbf n)$ with $|\mathbf r_j - \mathbf r_i + \sum n_k\mathbf a_k|<r_c$. How many images are needed? The distance between the cell faces spanned by the other two vectors is $h_k = V/|\mathbf a_l\times\mathbf a_m|$, so $|n_k|\le\lceil r_c/h_k\rceil$ (for wrapped atoms add one). Using $|\mathbf a_k|$ instead of $h_k$ is a common bug that misses neighbours in skewed cells.

```python
import numpy as np
from mlip import diamond, graphene, fcc, neighbors

for name, s in [("Si (bulk)", diamond(5.431)), ("Cu (bulk)", fcc(3.61)), ("graphene (2D)", graphene())]:
    row = []
    for rc in (3.0, 5.0, 6.0, 8.0):
        i, j, D, d = neighbors(s, rc)
        row.append(len(i) / len(s))
    print(f"{name:14s} neighbours within 3, 5, 6, 8 A:", [round(x) for x in row], " pbc =", s.pbc)
```

**Scaling.** In 3D, $n = \frac43\pi r_c^3\rho$; in a single layer $n = \pi r_c^2\rho_{2D}$. Going from 5 to 6 Å costs 73 % more neighbours in bulk but only 44 % more in a monolayer. You can afford a larger cutoff in 2D, and you need it: layers interact across a 3–3.5 Å gap, so a 5 Å cutoff sees only the nearest atoms of the next layer.

For large systems, sort atoms into boxes of side $r_c$ and search only the 27 (3D) or 9 (2D) adjacent boxes: cost $O(N)$. In MD use a skin $\delta$: build the list with $r_c+\delta$ and rebuild only when some atom has moved more than $\delta/2$.

## Applicability in 2D and 3D

| Topic | 3D | 2D |
|---|---|---|
| Periodicity | `pbc = (T, T, T)` | `pbc = (T, T, F)`, or vacuum larger than $r_c$ |
| Symmetry of E | Full O(3) | Still full O(3). **Do not** build a 2D-only (in-plane) model: ripples and bending need the third direction |
| Mirror $z\to-z$ | Not special | A flat one-atom-thick sheet has no force linear in out-of-plane displacement from $\sigma_h$; Janus layers break this |
| Cutoff | 5–6 Å typical | 6–8 Å if layers or substrates are present |
| Neighbours | grow as $r_c^3$ | grow as $r_c^2$ |

:::quiz single
A graphene model uses a 5 Å cutoff and periodic boundaries in all directions with $L_z = 4.5$ Å. What goes wrong?
- [ ] Nothing, since the layer is flat
- [x] The sheet interacts with its own image, so the model describes a stack, not a monolayer
- [ ] The forces are no longer equivariant
- [ ] The neighbour list becomes infinite
> The vacuum must exceed the cutoff of the MLIP (and the message-passing range is irrelevant here, because no edge crosses the vacuum). In DFT the vacuum must also be large enough for electrostatics and wavefunction tails.
:::

:::quiz multi
Which cutoff properties are needed for *continuous force constants* (phonons)?
- [x] $f_c(r_c) = 0$
- [x] $f_c'(r_c) = 0$
- [x] $f_c''(r_c) = 0$
- [ ] $f_c(0) = 0$
> Force constants contain second derivatives of the energy. The cosine cutoff has a finite second derivative at r_c, so force constants jump by a (small) amount when a neighbour crosses.
:::

## Review quiz

:::quiz single
The sum of all forces predicted by an MLIP is exactly zero because
- [ ] the network is deep
- [ ] forces are normalised after prediction
- [x] the energy depends only on relative positions
- [ ] the training data have zero total force
> It follows from translation invariance (section 2.1).
:::

:::quiz single
How many three-body terms does an atom with 40 neighbours have (unordered pairs)?
- [ ] 1600
- [ ] 40
- [ ] 80
- [x] 780
> 40·39/2 = 780.
:::

:::quiz multi
A model with $E=\sum_i\varepsilon_i(\mathcal N_i)$ and $r_c = 5$ Å
- [x] gives zero interaction between fragments separated by more than 5 Å
- [x] is size extensive
- [ ] describes Coulomb interactions between ions 20 Å apart
- [x] costs O(N)
> If no atom of one fragment lies within r_c of the other, no environment contains both, so E = E_A + E_B exactly.
:::

:::quiz single
Force constants of a strictly local model with cutoff $r_c$ extend up to
- [ ] $r_c/2$
- [ ] infinity
- [x] $2r_c$
- [ ] exactly $r_c$
> Atoms a and b both enter ε_i of a common neighbour i, so they couple up to 2r_c.
:::

:::quiz single
In a triclinic cell the number of periodic images needed along a lattice vector is determined by
- [ ] the length of the lattice vector
- [ ] the number of atoms
- [ ] the smallest angle
- [x] the distance between opposite cell faces
> In a skewed cell the face distance can be much smaller than the vector length.
:::

## Challenge questions

1. **Body order of EAM.** $\varepsilon_i = -\sqrt{\sum_jf(r_{ij})}$. What is its three-body term, and does the expansion terminate?

:::answer Answer
With $f_j = f(r_{ij})$, inclusion–exclusion gives $v_2 = -\sqrt{f_j}$ and $v_3(j,k) = -\sqrt{f_j+f_k}+\sqrt{f_j}+\sqrt{f_k}>0$. The three-body term is positive: a second neighbour adds less bonding than the first, the saturation of metallic bonds. The expansion does not terminate, because the square root is not a polynomial. EAM has infinite body order but no *angular* information, since $v_3$ does not depend on the angle.
:::

2. **How local are graphene's forces?** Metals and semimetals have power-law density matrices. Why do local models still work?

:::answer Answer
The coefficients of the power-law tail are small, the oscillating contributions of many distant atoms partly cancel, and any finite electronic temperature (smearing) restores exponential decay with a length of order $\hbar v_F/\pi k_BT$. What a short-ranged model cannot give are features tied to the Fermi surface, such as sharp Kohn anomalies at $\Gamma$ and K in graphene's optical branches: these need a long real-space range.
:::

**Read next.** Kohn, *Phys. Rev. Lett.* 76, 3168 (1996); Prodan and Kohn, *PNAS* 102, 11635 (2005). Bartók, Kondor and Csányi, *Phys. Rev. B* 87, 184115 (2013). Musil et al., "Physics-inspired structural representations", *Chem. Rev.* 121, 9759 (2021).
