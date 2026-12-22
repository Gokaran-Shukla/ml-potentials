---
title: "Transformers, SO(2) Tricks and Unconstrained Models"
part: Part III · Graph and Equivariant Networks
focus: ★★★ Essential
time: 7 h
summary: The architectures at the top of current benchmarks. Equivariant attention, the eSCN reduction from SO(3) to SO(2) derived, eSEN and UMA, EquiformerV2 and V3, GRACE, DPA-3 and DPA-4, PET and ORB. When forces are not gradients, how much energy MD gains or loses, and why smoothness decides about phonons.
---

Since 2023 the largest models have been trained on 10⁸ structures. Their design is driven by two questions: how to make high angular resolution cheap, and how much symmetry to build in.

## 14.1 Equivariant attention

In a transformer, messages are weighted by learned **attention coefficients**. For a graph with invariant features $f_{ij}$,

$$a_{ij} = \frac{\exp(z_{ij})}{\sum_{k\in\mathcal N(i)}\exp(z_{ik})},\qquad z_{ij} = \mathbf a^T\sigma(f_{ij}),\qquad m_i = \sum_ja_{ij}\,v_{ij},$$

where $v_{ij}$ is an equivariant value built by a tensor product. Because $a_{ij}$ is invariant and $v_{ij}$ equivariant, $m_i$ is equivariant (Equiformer, Liao and Smidt).

**A hidden problem: continuity.** The softmax normalises over neighbours. When an atom $k$ enters the cutoff, the denominator jumps by $e^{z_{ik}}$ and all weights change suddenly. The remedy is to include the envelope inside the normalisation, $a_{ij} = u(r_{ij})e^{z_{ij}}/\sum_ku(r_{ik})e^{z_{ik}}$, which goes to the old value smoothly as $u\to0$. (If a single neighbour remains, the ratio is 1 up to the cutoff, so the value must carry another factor $u$.) Similarly, limiting the graph to the *k nearest neighbours* is discontinuous when two neighbours exchange rank.

:::quiz single
A model keeps only the 20 nearest neighbours within 6 Å. Why is this harmful for MD and phonons?
- [ ] It makes the model non-equivariant
- [x] When the 20th and 21st neighbours swap order, features jump, so the energy surface is discontinuous
- [ ] It makes the model slower
- [ ] It breaks translation invariance
> In crystals with high symmetry, shells of equal distance are cut arbitrarily, which even breaks the crystal symmetry. Smooth models use all neighbours within the cutoff.
:::

## 14.2 From SO(3) to SO(2): the eSCN trick

A full tensor product $h_j\otimes Y(\hat{\mathbf r}_{ij})$ costs $O(l_{max}^6)$. **Idea** (Passaro and Zitnick, 2023): rotate the coordinate system so that the edge points along the $z$ axis.

**Step 1.** In the rotated frame, $Y_{l_2m_2}(\hat z) = \sqrt{\frac{2l_2+1}{4\pi}}\,\delta_{m_20}$: only $m_2 = 0$ remains.

**Step 2.** The Clebsch–Gordan coefficient (complex basis) needs $m_3 = m_1+m_2 = m_1$. The product becomes diagonal in $m$:

$$m^{(l_3)}_{m} = \sum_{l_1l_2}R_{l_1l_2l_3}(r)\sqrt{\tfrac{2l_2+1}{4\pi}}\,C^{l_3m}_{l_1m,l_20}\,\tilde h^{(l_1)}_{m} .$$

**Step 3.** For fixed $(l_1,l_3,m)$ the sum over $l_2$ is just a number that depends on $r$. Replace it by a free weight $w^{(m)}_{l_1l_3}(r)$. The remaining symmetry is rotation about $z$, SO(2), which multiplies $m$-components by $e^{im\varphi}$. In the real basis the components $(m,-m)$ rotate as a two-dimensional vector, and the maps commuting with such rotations are complex numbers:

$$\begin{pmatrix}y_m\\y_{-m}\end{pmatrix} = \sum_{l_1}\begin{pmatrix}w_1&-w_2\\w_2&w_1\end{pmatrix}\begin{pmatrix}\tilde h_{l_1,m}\\\tilde h_{l_1,-m}\end{pmatrix}.$$

**Step 4.** Rotate back with $D^{l}(R^{-1})$.

The total cost is $O(l_{max}^3)$: the rotations cost $\sum_l(2l+1)^2$ and the linear maps $\sum_m(l_{max}-m)^2$. This makes $l_{max} = 6$–8 affordable. **EquiformerV2**, **eSEN**, **UMA**, EquiformerV3 and **DPA-4** use this idea.

```python
import numpy as np
from mlip import coupling, wigner_d, real_sph_harm, random_rotation

def rotation_to_z(u):
    """Rotation matrix that takes the unit vector u to the z axis."""
    a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(a, u); x /= np.linalg.norm(x); return np.array([x, np.cross(u, x), u])

rng = np.random.default_rng(0); l1, l3 = 2, 3; h = rng.standard_normal(2 * l1 + 1)
u = rng.standard_normal(3); u /= np.linalg.norm(u); R = rotation_to_z(u); z = np.array([[0, 0, 1.0]])
w = {l2: rng.standard_normal() for l2 in range(abs(l1 - l3), l1 + l3 + 1) if (l1 + l2 + l3) % 2 == 0}
full = sum(w[l2] * np.einsum("abc,a,b->c", coupling(l1, l2, l3), h, real_sph_harm(u[None], l2)[0, l2 * l2:]) for l2 in w)
M = sum(w[l2] * np.einsum("abc,b->ca", coupling(l1, l2, l3), real_sph_harm(z, l2)[0, l2 * l2:]) for l2 in w)     # map in the aligned frame
trick = wigner_d(l3, R).T @ (M @ (wigner_d(l1, R) @ h))
print("full tensor product :", np.round(full, 5)); print("rotate, SO(2), back :", np.round(trick, 5))
print("aligned map, rows m3 = -3..3, columns m1 = -2..2 (only |m1| = |m3| survives):"); print(np.round(M, 3))
```

:::quiz multi
In the edge-aligned frame of eSCN
- [x] only $m_2 = 0$ of the edge harmonic is nonzero
- [x] the tensor product becomes diagonal in $|m|$
- [ ] the message no longer needs to be rotated back
- [x] the remaining symmetry is SO(2)
> Features must return to the common frame before they are summed over neighbours, since each edge has its own aligned frame.
:::

## 14.3 The current architectures

| Model | Symmetry | Main ideas |
|---|---|---|
| **EquiformerV2 / OMat24 eqV2** | SO(3) by eSCN | Attention, high $l$; first versions predict forces directly |
| **eSEN** | SO(3) | eSCN backbone made smooth: envelope everywhere, no neighbour limit, conservative fine-tuning |
| **UMA** (S, M) | SO(3) | eSEN with a *mixture of linear experts*; molecules, materials, catalysis, MOFs in one model |
| **EquiformerV3** | SO(3) | Smooth attention, new activations; near the top of Matbench Discovery in 2026 |
| **GRACE** (1L, 2L, 3L) | O(3) | Graph ACE: tree-structured many-body basis; excellent speed–accuracy balance |
| **MACE-MH** | O(3) | MACE with several heads trained on several DFT levels |
| **SevenNet-MF / Omni** | O(3) | NequIP with multi-fidelity training |
| **NequIP-OAM, Allegro-OAM** | O(3) / SO(3) | Foundation versions of Module 12 |
| **DPA-3, DPA-4** | Invariant line graphs; SO(2) convolutions | Multitask training |
| **MatterSim** | Invariant | M3GNet scaled up, active learning over T and P |
| **ORB-v3** | Unconstrained | Fast; conservative and direct variants; learned rotational symmetry |
| **PET, PET-MAD** | Unconstrained | Transformer on edges with rotational augmentation |
| **TACE, HotPP, CACE, TensorNet** | Cartesian tensors | No Clebsch–Gordan coefficients |

**Mixture of linear experts (UMA).** Every linear layer is $W = \sum_e\alpha_eW_e$, where $\alpha = \mathrm{softmax}(\mathrm{MLP}(\text{composition, charge, spin, task}))$ depends only on *global* information. For a given simulation $\alpha$ is constant, so the experts can be merged once into one matrix: the cost of MD is that of a single small model.

**A recent view** (review by the ACE/GRACE group, arXiv:2611.22444, 2026): essentially all of these are different evaluations of a graph cluster expansion. They differ in whether many-body terms come from explicit products or from learned nonlinear updates, and in depth.

## 14.4 Direct forces are not conservative

Some models predict forces with an output head, $\mathbf F_i = f_\theta(\dots)$, 2–3 times faster because no backward pass is needed. In general such a field is not a gradient. Along a trajectory the energy changes by the work of the non-conservative part. For a closed loop,

$$\oint\mathbf F\cdot d\mathbf r = \int(\nabla\times\mathbf F)\cdot d\mathbf S\neq0 .$$

**Split** $\mathbf F = -\nabla E+\boldsymbol\delta$. Then $\frac{d}{dt}(E+T) = \sum_i\mathbf v_i\cdot\boldsymbol\delta_i$. If $\boldsymbol\delta$ were random noise, uncorrelated in time, this would be a random walk (heating as in a Langevin equation without friction). A systematic curl gives a steady drift.

:::widget curl
:::

```python
import numpy as np
from mlip import diamond, supercell, StillingerWeber, velocities, verlet

class WithCurl:
    """Exact Stillinger-Weber forces plus a small rotational (non-gradient) part of relative size c."""
    def __init__(self, c, ref): self.p, self.c, self.ref, self.sq = StillingerWeber(), c, ref, []
    def compute(self, s):
        E, F, W = self.p.compute(s); dF = self.c * np.cross([0, 0, 1.0], s.pos - self.ref)      # curl = 2c along z
        self.sq.append((dF ** 2).mean()); return E, F + dF, W
s = diamond(); v = velocities(s, 600, 1)
print(" c (eV/A^2)   force error (meV/A)   total energy change after 2 ps (meV/atom)")
for c in (0.0, 0.02, 0.05, 0.1):
    pot = WithCurl(c, s.pos.copy()); _, _, log = verlet(s, pot, v, 1.0, 2000); tot = log.sum(1) / 8
    err = 1000 * np.sqrt(np.mean(pot.sq))
    print(f"{c:9.2f} {err:16.1f} {1000 * (tot[-1] - tot[0]):28.2f}")
```

The conservative run keeps its energy. With a rotational error of only a few meV/Å, a size usually called excellent, the energy rises steadily; at the rate of the last line a nanosecond adds of the order of 0.1–0.2 eV per atom, enough to melt the crystal. **Rules**: use direct forces for pre-relaxation or with a thermostat, if at all; use conservative models for NVE, phonons, elastic constants and free energies. Heat transport with Green–Kubo needs conservative forces because the heat current is defined from the energy.

:::exercise Detect a non-conservative model
Write `asymmetry(force, x, h)` that builds the Jacobian $J_{ab} = \partial F_a/\partial x_b$ by central differences and returns $\|J-J^T\|_F/\|J+J^T\|_F$: zero for a gradient field.

```python starter
import numpy as np

def asymmetry(force, x, h=1e-4):
    return 0.5
```

```python solution
import numpy as np

def asymmetry(force, x, h=1e-4):
    n = len(x)
    J = np.zeros((n, n))
    for b in range(n):
        e = np.zeros(n); e[b] = h
        J[:, b] = (force(x + e) - force(x - e)) / (2 * h)
    return np.linalg.norm(J - J.T) / np.linalg.norm(J + J.T)
```

```python tests
import numpy as np
A = np.random.default_rng(0).standard_normal((6, 6)); S = A + A.T
grad_field = lambda x: -S @ x - 0.4 * x ** 3
x = np.linspace(-1, 1, 6)
check(asymmetry(grad_field, x) < 1e-8, "a gradient field has a symmetric Jacobian")
B = 0.1 * (A - A.T)
check_close(asymmetry(lambda x: -S @ x + B @ x, 0 * x), np.linalg.norm(B) / np.linalg.norm(S), "the antisymmetric part is measured exactly", tol=1e-6)
```

**Line by line.** $J_{ab} = -\partial^2E/\partial x_a\partial x_b$ is symmetric if $E$ exists (equality of mixed derivatives). For a crystal, $J$ is minus the force-constant matrix: a direct-force model gives a non-symmetric dynamical matrix, whose eigenvalues can be complex.
:::

## 14.5 Learned symmetry: how large is the error?

Unconstrained models are trained with random rotations. To measure what remains, rotate a structure many times and compute the standard deviation of $E(R\mathbf r)$ and of $R^{-1}\mathbf F(R\mathbf r)$. Averaging predictions over rotations reduces the error at proportional cost. Check quantities that depend on small differences: magnitudes of a few meV per cell can compete with stacking energies in 2D or with magnetic anisotropy.

## Applicability in 2D and 3D

- **3D**: these models lead bulk benchmarks for stability, relaxation and thermal conductivity.
- **2D**: an independent benchmark across dimensionalities (2025) found excellent results in 3D and progressively lower accuracy in 2D, 1D and 0D, with eSEN keeping good accuracy in all; a 2026 benchmark of 2D mechanics and phonons also singled out eSEN-30M-OAM. The reason is mostly the training data, which are dominated by bulk crystals.
- **Direct-force models should not be used for ZA phonons**: the acoustic sum rule and the symmetry of the force constants, which fix the quadratic dispersion, are not guaranteed (Module 21).

:::quiz single
You compute phonons of a monolayer with a direct-force model and find small complex or imaginary frequencies near Γ. First thing to try?
- [ ] A larger supercell
- [x] A conservative model, or the conservative variant of the same model
- [ ] A smaller displacement
- [ ] A higher temperature
> The force-constant matrix of a non-gradient field is not symmetric. Imposing symmetry afterwards hides the problem but does not make the model right.
:::

## Review quiz

:::quiz single
In the edge-aligned frame, which edge harmonics are nonzero?
- [ ] Only l = 0
- [x] Those with m = 0
- [ ] Those with m = l
- [ ] All
> Y_lm(z) ∝ δ_{m0}.
:::

:::quiz single
Including the envelope inside the softmax normalisation
- [ ] makes the model faster
- [x] makes attention weights continuous when neighbours enter the cutoff
- [ ] breaks symmetry
- [ ] removes the need for forces
> Otherwise the denominator jumps.
:::

:::quiz multi
Direct-force models
- [x] are faster per step
- [x] can drift in NVE
- [ ] have exact Born–Huang invariance
- [x] may give non-symmetric force constants
> No energy function guarantees these identities.
:::

:::quiz single
UMA's mixture of linear experts can be merged before MD because
- [ ] it uses one expert only
- [x] the mixing coefficients depend only on global quantities that stay constant
- [ ] MD is linear
- [ ] the experts are identical
> Composition, charge, spin and task do not change during the run.
:::

:::quiz single
A field $\mathbf F$ is conservative exactly when
- [ ] it is bounded
- [x] its Jacobian is symmetric (on a simply connected domain)
- [ ] it is smooth
- [ ] it sums to zero
> Equality of mixed second derivatives.
:::

## Challenge questions

1. **Cost.** Compare $l_{max}^6$ with $l_{max}^3$ scaling for $l_{max} = 2$ and $l_{max} = 6$.

:::answer Answer
From 2 to 6 the full product grows by $3^6 = 729$, the SO(2) version by $3^3 = 27$. Prefactors are different (two Wigner rotations per edge), so for $l_{max}\le2$ the direct product with good Clebsch–Gordan kernels is competitive, which is why MACE and NequIP use it.
:::

2. **When is a direct force acceptable?** Give an example and a test.

:::answer Answer
Pre-relaxation of thousands of candidate structures, followed by a final relaxation with a conservative model: errors in the path do not matter. A test: run NVE for 100 ps and require a drift below about 0.1 meV/atom/ps, and compare with the conservative variant.
:::

**Read next.** Passaro and Zitnick, ICML 2023 (eSCN). Liao et al., "EquiformerV2", ICLR 2024. Fu et al., "Learning smooth and expressive interatomic potentials" (eSEN), ICML 2025. Wood et al., "UMA", arXiv:2506.23971. Rhodes et al., "Orb-v3", arXiv:2504.06231. Bigi, Langer and Ceriotti, "The dark side of the forces", ICML 2025. Bochkarev, Lysogorskiy and Drautz, "GRACE", *Phys. Rev. X* 14, 021036 (2024). Li et al., "DPA4", arXiv:2606.02419.
