---
title: "Linear Potentials: SNAP, Moment Tensor Potentials and Ultra-Fast Splines"
part: Part II · Descriptors, Kernels and Linear Models
focus: ★★★ Essential
time: 6 h
summary: Three potentials that are linear in their coefficients. SNAP and the bispectrum derived from hyperspherical harmonics and Clebsch-Gordan coefficients; moment tensors and why their contractions form a complete polynomial basis; ultra-fast two- and three-body B-spline potentials. Convex training, extrapolation control and speed.
---

If the descriptor is rich enough, the regression can be linear: $E = \sum_i\sum_kc_kB_{ik}$. Training is then a convex problem with one solution, evaluation is fast, and the statistics of Module 03 apply exactly.

## 7.1 SNAP: the bispectrum

**Step 1: put the neighbourhood on a sphere.** SNAP (Thompson et al., 2015) maps each neighbour vector $\mathbf r = (r,\theta,\phi)$ to a point on the unit sphere in four dimensions, using a third angle

$$\theta_0 = \theta_0^{max}\,\frac r{r_c},\qquad(\cos\tfrac{\theta_0}2,\ \sin\tfrac{\theta_0}2\,\hat{\mathbf r})\in S^3 .$$

The radial coordinate becomes an angle, so no separate radial basis is needed.

**Step 2: expand** the neighbour density in the hyperspherical harmonics $U^j_{mm'}(\theta_0,\theta,\phi)$, which are the Wigner matrices of SU(2), $j = 0,\frac12,1,\dots$:

$$u^j_{mm'} = U^j_{mm'}(0,0,0)+\sum_{r_{ik}<r_c}f_c(r_{ik})\,w_{Z_k}\,U^j_{mm'}(\theta_0,\theta,\phi).$$

The first term is the central atom; $w_Z$ is an element weight.

**Step 3: build invariants.** Under a rotation, the vector $\mathbf u^j$ is multiplied by a unitary matrix. The product $\mathbf u^{j_1}\otimes\mathbf u^{j_2}$ transforms as a tensor product, which the Clebsch–Gordan matrix $C$ reduces into irreducible blocks $j = |j_1-j_2|,\dots,j_1+j_2$. The projection onto block $j$ rotates exactly like $\mathbf u^j$; its scalar product with $\mathbf u^j$ is therefore invariant:

$$\boxed{\;B_{j_1j_2j} = \sum_{m_1m_1'}\sum_{m_2m_2'}\sum_{mm'}(u^j_{mm'})^*\,H^{jmm'}_{j_1m_1m_1',\,j_2m_2m_2'}\,u^{j_1}_{m_1m_1'}u^{j_2}_{m_2m_2'}\;}$$

with $H = C\,C$ a product of two ordinary Clebsch–Gordan coefficients. Three factors of the density mean three neighbours plus the centre: **four-body** terms. With $2J_{max} = 8$ there are 55 components for one element.

**The same construction in three dimensions** uses $c_{nlm}$ and one Clebsch–Gordan coefficient, $B_{n;l_1l_2l_3} = \sum c^*_{nl_3m_3}C^{l_3m_3}_{l_1m_1l_2m_2}c_{nl_1m_1}c_{nl_2m_2}$, and reappears in ACE and MACE.

**Model**: $E = \sum_i[\beta_0+\boldsymbol\beta\cdot\mathbf B_i]$. **qSNAP** adds $\frac12\mathbf B_i^T\alpha\mathbf B_i$, products of two four-body terms (seven-body), with $55+55\cdot56/2 = 1595$ coefficients. SNAP is usually combined with a ZBL repulsion for short distances and is optimised for GPUs in LAMMPS (`pair_style snap`).

:::quiz single
Why is the bispectrum component $B_{j_1j_2j}$ invariant under rotations?
- [ ] Because it contains only distances
- [x] Because the Clebsch–Gordan projection of $u^{j_1}\otimes u^{j_2}$ rotates exactly like $u^j$, and the scalar product of two such vectors is unchanged
- [ ] Because it is averaged over random rotations
- [ ] Because $j$ is a half-integer
> Unitary matrices cancel in the scalar product. This coupling idea is the core of all equivariant networks.
:::

## 7.2 Moment tensor potentials

Shapeev (2016) avoids spherical harmonics. For neighbours $\mathbf r_{ij}$ of type $z_j$ around $i$, define **moment tensors**

$$\boxed{\;M_{\mu,\nu}(\mathbf n_i) = \sum_jf_\mu(r_{ij},z_i,z_j)\,\underbrace{\mathbf r_{ij}\otimes\dots\otimes\mathbf r_{ij}}_{\nu\text{ times}}\;}$$

$M_{\mu,0}$ is a number (a "mass"), $M_{\mu,1}$ a vector (dipole), $M_{\mu,2}$ a $3\times3$ matrix (second moment). The radial functions are $f_\mu(r) = \sum_\beta c^{(\beta)}_{\mu z_iz_j}\varphi_\beta(r)(r_c-r)^2$ with Chebyshev polynomials $\varphi_\beta$.

**Invariance.** Under a rotation $Q$ every index is multiplied by $Q$. Full contraction of all indices uses $Q^TQ = 1$ for each pair, so any complete contraction is a scalar, for example

$$M_{0,0},\quad M_{0,1}\cdot M_{1,1},\quad M_{0,2}:M_{0,2},\quad(M_{0,2}M_{0,1})\cdot M_{0,1},\quad\mathrm{tr}(M_{0,2}^3).$$

**Completeness.** By the first fundamental theorem of invariant theory, every rotation-invariant polynomial of a set of vectors is a polynomial in their scalar products. A product such as $\sum_{jk}f(r_j)g(r_k)(\mathbf r_j\cdot\mathbf r_k)^\nu$ equals $M_{f,\nu}:M_{g,\nu}$, because $(\mathbf r_j\cdot\mathbf r_k)^\nu = \mathbf r_j^{\otimes\nu}:\mathbf r_k^{\otimes\nu}$. Products over more neighbours give general contractions. Therefore contractions of moment tensors span all permutation- and rotation-invariant polynomials: the basis can be made as accurate as desired, at a cost **linear** in the number of neighbours, since each $M$ is one sum.

**Levels.** To truncate, assign $\mathrm{lev}\,M_{\mu,\nu} = 2+4\mu+\nu$, add levels in products, and keep all contractions with $\mathrm{lev}\,B\le\mathrm{lev}_{max}$. Then $\varepsilon_i = \sum_\alpha\xi_\alpha B_\alpha(\mathbf n_i)$. The $\xi$ are linear; the radial coefficients are optimised by a quasi-Newton method.

**Link to spherical harmonics.** The tensor $\hat{\mathbf r}^{\otimes\nu}$ is reducible: $\nu = 2$ contains $l = 0$ (trace) and $l = 2$ (traceless part). MTP and ACE span the same space with different bases.

:::exercise Moment tensors and their contractions
Write `mtp_basis(D, rc)` for neighbour vectors `D` of one atom, with $f(r) = (r_c-r)^2$ inside the cutoff. Return the four invariants $M_0$, $M_1\cdot M_1$, $M_2:M_2$ and $M_1^TM_2M_1$, where $M_\nu = \sum_jf(r_j)\mathbf r_j^{\otimes\nu}$.

```python starter
import numpy as np

def mtp_basis(D, rc):
    return np.zeros(4)
```

```python solution
import numpy as np

def mtp_basis(D, rc):
    r = np.linalg.norm(D, axis=1)
    f = np.where(r < rc, (rc - r) ** 2, 0.0)
    M0 = f.sum()
    M1 = f @ D
    M2 = np.einsum("j,ja,jb->ab", f, D, D)
    return np.array([M0, M1 @ M1, np.sum(M2 * M2), M1 @ M2 @ M1])
```

```python tests
import numpy as np
from mlip import random_rotation
rng = np.random.default_rng(0); D = rng.uniform(-3, 3, (12, 3)); b = mtp_basis(D, 5.0)
check(np.all(np.abs(b) > 1e-6), "all four invariants are nonzero for a random environment")
check_close(mtp_basis(D @ random_rotation(1).T, 5.0) / b, np.ones(4), "invariant under rotation", tol=1e-9)
check_close(mtp_basis(-D, 5.0) / b, np.ones(4), "invariant under inversion", tol=1e-9)
check_close(mtp_basis(D[rng.permutation(12)], 5.0) / b, np.ones(4), "invariant under permutation", tol=1e-9)
r = np.linalg.norm(D, axis=1); f = np.where(r < 5, (5 - r) ** 2, 0)
check_close(b[2] / np.sum(np.outer(f, f) * (D @ D.T) ** 2), 1.0, "M2:M2 equals the double sum of (r_j . r_k)^2", tol=1e-9)
```

**Line by line.** Each moment is one sum over neighbours. The last test is the density trick: a sum over all pairs, $O(n^2)$, is computed in $O(n)$. $M_1^TM_2M_1$ involves three neighbours and is a four-body term.
:::

### Active learning built in

Because the model is (nearly) linear, extrapolation can be measured geometrically. Choose $m$ training environments whose basis vectors form the $m\times m$ matrix $A$ with maximal $|\det A|$ (algorithm MaxVol). For a new environment $\mathbf b$, write $\mathbf b = \sum_kc_k\mathbf a_k$; the **extrapolation grade** is

$$\gamma = \max_k|c_k| = \max_k|(\mathbf b^TA^{-1})_k| .$$

If $\gamma\le1$ the prediction is an interpolation of training values, since replacing row $k$ by $\mathbf b$ changes the determinant by the factor $c_k$ (Cramer's rule). In MLIP-2/3 one breaks MD when $\gamma$ exceeds about 2–10 and computes the structure with DFT. Module 18 derives this in detail.

## 7.3 Ultra-fast potentials: UF2 and UF3

Xie, Rupp and Hennig (2023) keep only low body orders but represent them exactly by **B-splines**:

$$E = \sum_{i<j}V_2(r_{ij})+\sum_i\sum_{j<k}V_3(r_{ij},r_{ik},r_{jk}),$$

$$V_2(r) = \sum_nc_nB_n(r),\qquad V_3 = \sum_{lmn}c_{lmn}B_l(r_{ij})B_m(r_{ik})B_n(r_{jk}).$$

A cubic B-spline is defined by the Cox–de Boor recursion

$$B_{n,0}(r) = \begin{cases}1&t_n\le r<t_{n+1}\\0\end{cases},\qquad B_{n,d+1}(r) = \frac{r-t_n}{t_{n+d+1}-t_n}B_{n,d}(r)+\frac{t_{n+d+2}-r}{t_{n+d+2}-t_{n+1}}B_{n+1,d}(r).$$

**Why it is fast**: only 4 splines are nonzero at any $r$ (64 products for $V_3$), however many coefficients there are. The cost does not grow with resolution. UF2 is as fast as a Lennard-Jones potential, UF3 similar to a Tersoff or Stillinger–Weber potential.

**Regularisation** uses the curvature of the function, $\lambda\sum_n(c_{n-1}-2c_n+c_{n+1})^2$, which gives smooth, *plottable* potentials: you can look at the learned $V_2(r)$ and judge it, a rare advantage.

```python
import numpy as np
from mlip import LennardJones, Morse, StillingerWeber, fcc, diamond, rattle, neighbors, scatter, ridge, rmse

def bspline(r, t, d=3):
    """All cubic B-splines on the knots t and their derivatives, by the Cox-de Boor recursion."""
    B = [((r[:, None] >= t[None, :-1]) & (r[:, None] < t[None, 1:])).astype(float)]
    for k in range(1, d + 1):
        P = B[-1]; m = len(t) - 1 - k
        l = (r[:, None] - t[None, :m]) / (t[k:k + m] - t[:m]); u = (t[k + 1:k + 1 + m] - r[:, None]) / (t[k + 1:k + 1 + m] - t[1:1 + m])
        B.append(l * P[:, :m] + u * P[:, 1:m + 1])
    m = len(t) - 1 - d
    dB = d * (B[d - 1][:, :m] / (t[d:d + m] - t[:m]) - B[d - 1][:, 1:m + 1] / (t[d + 1:d + 1 + m] - t[1:1 + m]))
    return B[d], dB

def uf2_rows(s, t, rc):
    i, j, D, r = neighbors(s, rc); B, dB = bspline(r, t); B, dB = B[:, :-3], dB[:, :-3]      # last 3 dropped: smooth at rc
    g = 0.5 * dB[:, :, None] * (D / r[:, None])[:, None, :]
    F = scatter(i, g, len(s)) - scatter(j, g, len(s))
    return 0.5 * B.sum(0) / len(s), F.transpose(0, 2, 1).reshape(3 * len(s), -1)

def fit(pot, structures, tests, rmin, rc, nk=20):
    h = (rc - rmin) / nk; t = rmin + h * np.arange(-3, nk + 4); t[-4] = rc
    build = lambda S: (np.vstack([np.vstack([10 * e[None], f]) for e, f in (uf2_rows(s, t, rc) for s in S)]),
                       np.concatenate([np.r_[10 * pot.energy(s) / len(s), pot.compute(s)[1].ravel()] for s in S]))
    A, y = build(structures); At, yt = build(tests); c = ridge(A, y, 1e-6)
    f = np.ones(len(yt), bool); f[::3 * len(tests[0]) + 1] = False
    return rmse((At @ c)[f], yt[f]), yt[f].std()

lj = LennardJones(rc=7.5)
S = [rattle(fcc(5.3 * (1 + 0.02 * np.sin(k)), 2, 39.95), 0.15, k) for k in range(8)]
e, sd = fit(lj, S[:6], S[6:], 2.9, 7.5); print(f"UF2 on Lennard-Jones argon : force RMSE {1000 * e:7.3f} meV/A, spread {1000 * sd:.0f}")
sw = StillingerWeber()
S = [rattle(diamond(5.431 * (1 + 0.02 * np.sin(k))), 0.12, k) for k in range(40)]
e, sd = fit(sw, S[:32], S[32:], 1.8, 4.5); print(f"UF2 on Stillinger-Weber Si : force RMSE {1000 * e:7.1f} meV/A, spread {1000 * sd:.0f}")
```

The two-body model is nearly exact for a pair potential and has an irreducible force error of about 0.2 eV/Å for silicon, 400 times larger: the missing three-body term.

:::quiz multi
Compared with a neural network, a linear potential such as MTP, SNAP or UF3
- [x] has a loss with a single minimum (for fixed radial functions)
- [x] allows cheap, exact D-optimality active learning
- [ ] has forces that are not gradients of the energy
- [x] usually needs less data to be stable
- [ ] cannot be used for alloys
> Linearity in the coefficients does not limit the nonlinearity in positions. Forces are analytic gradients of the basis functions.
:::

## Applicability in 2D and 3D

| | 3D | 2D |
|---|---|---|
| SNAP/qSNAP | Refractory metals, W–Be plasma-facing materials, InP, extreme conditions (carbon at TPa) | Few applications; element weights limit chemistry |
| MTP | Excellent for alloys, thermal conductivity, diffusion; strong active learning | **Among the most used for 2D**: thermal conductivity, mechanical strength and thermal expansion of hundreds of monolayers |
| UF3 | Large-scale metals, fast screening | Good for single-element sheets; three-body only |

For 2D phonons with MTP: train on short AIMD runs at 50–700 K for a 100–200 atom cell plus strained cells; level 16–20 and a 6 Å cutoff usually give the ZA branch correctly (Mortazavi et al., 2020 and later). Increase the cutoff to cover the whole layer thickness for TMDs (S–S across the layer: 3.1 Å; next Mo–Mo: 3.2 Å).

:::quiz single
A UF2 (pair) model is fitted to graphene with excellent training forces for in-plane vibrations near equilibrium. Which property must fail?
- [ ] The bond length
- [x] The bending rigidity and the relation between bulk and shear modulus
- [ ] The number of phonon branches
- [ ] Energy conservation
> A nearest-neighbour pair potential gives no bending stiffness: tilting bonds at fixed length costs nothing. Angular or higher terms are required.
:::

## Review quiz

:::quiz single
Which operation makes $M_{0,2}M_{0,1}\cdot M_{0,1}$ a scalar?
- [ ] Multiplying by the cutoff
- [ ] Taking the logarithm
- [ ] Averaging over atoms
- [x] Full contraction of all Cartesian indices
> Each contracted index pair contributes QᵀQ = 1.
:::

:::quiz single
In MTP, the cost of computing all moments for one atom scales with the number of neighbours n as
- [x] n
- [ ] n³
- [ ] n²
- [ ] log n
> Each moment is a single sum over neighbours.
:::

:::quiz multi
UF3 potentials
- [x] are linear in their coefficients
- [x] can be plotted and inspected
- [x] use a fixed small number of nonzero splines at each evaluation
- [ ] contain five-body terms
> UF3 stops at three-body terms.
:::

:::quiz single
Quadratic SNAP adds
- [ ] a longer cutoff
- [ ] an attention layer
- [x] products of pairs of bispectrum components
- [ ] electrostatics
> This raises the body order to seven while staying linear in the coefficients.
:::

:::quiz single
For monolayer MoS₂ an MTP cutoff of 4 Å is risky because
- [ ] MTP needs at least 10 Å
- [ ] sulfur is light
- [x] it misses second-shell interactions and the coupling across the S–Mo–S sandwich
- [ ] the basis becomes incomplete in 2D
> S–S across the layer and Mo–Mo distances are about 3.1–3.2 Å, near the edge where the cutoff function is small.
:::

## Challenge questions

1. **Count body orders.** What is the body order of $M_{0,2}:M_{1,2}$ and of $\mathrm{tr}(M_{0,2}^3)$? How many arithmetic operations do they need for $n$ neighbours?

:::answer Answer
The number of moment factors is the number of neighbours involved: two factors give three-body terms, three factors give four-body terms. Each moment costs $O(n)$ (six independent components for $\nu = 2$); the contraction costs a constant (9 or 27 multiplications). Explicit summation would cost $O(n^2)$ and $O(n^3)$.
:::

2. **Is the bispectrum sensitive to handedness?** Can SNAP distinguish a chiral environment from its mirror image?

:::answer Answer
For even $l_1+l_2+l_3$ the invariant is unchanged by inversion; for odd sums it changes sign. Energies are invariant under inversion, so odd terms must be excluded (or appear in products of two). An invariant energy model therefore gives the two mirror images the same energy, as it must. A chirality-sensitive *response*, such as a pseudoscalar property, needs the odd terms.
:::

**Read next.** Thompson et al., *J. Comput. Phys.* 285, 316 (2015). Shapeev, *Multiscale Model. Simul.* 14, 1153 (2016). Novikov et al., "The MLIP package", *Mach. Learn.: Sci. Technol.* 2, 025002 (2021). Xie, Rupp and Hennig, *npj Comput. Mater.* 9, 162 (2023). Mortazavi et al., *Appl. Mater. Today* 20, 100685 (2020).
