---
title: "Equivariance: Representations of SO(3) and O(3)"
part: Part III · Graph and Equivariant Networks
focus: ★★★ Essential
time: 8 h
summary: The mathematics behind NequIP, MACE and Equiformer, from the definition of a representation to working code. Spherical harmonics, Wigner matrices, tensor products and Clebsch-Gordan coefficients derived and computed numerically, parity, Schur's lemma and why weights may only act on channels, equivariant nonlinearities, and the Cartesian route.
---

An invariant network reduces geometry to distances and angles before learning. An **equivariant** network keeps vectors and tensors as features, which rotate with the crystal. Messages can then carry directions.

## 11.1 Definitions

A **representation** of a group $G$ is a set of matrices $D(g)$ with $D(g_1g_2) = D(g_1)D(g_2)$. A map $f:X\to Y$ is **equivariant** if

$$f(D_X(g)x) = D_Y(g)f(x)\qquad\text{for all }g .$$

Invariance is the case $D_Y = 1$. **Composition**: if $f_1$ and $f_2$ are equivariant, so is $f_2\circ f_1$: $f_2(f_1(D_Xx)) = f_2(D_Yf_1(x)) = D_Zf_2(f_1(x))$. A network is therefore equivariant if every layer is.

**Irreducible representations of SO(3)** are labelled by $l = 0,1,2,\dots$, with dimension $2l+1$: scalars ($l = 0$), vectors ($l = 1$), traceless symmetric matrices ($l = 2$). Every representation decomposes into these blocks. A feature in an equivariant network is a list $h^{(l)}_{cm}$, with a **channel** index $c$ and $m = -l,\dots,l$, and rotates as $h^{(l)}_{cm}\to\sum_{m'}D^l_{mm'}(R)h^{(l)}_{cm'}$.

## 11.2 Spherical harmonics are the equivariant functions of a direction

**Claim.** $Y_l(R\hat{\mathbf r}) = D^l(R)\,Y_l(\hat{\mathbf r})$.

**Proof.** The solid harmonics $r^lY_{lm}$ are the homogeneous polynomials of degree $l$ satisfying $\nabla^2p = 0$. The Laplacian commutes with rotations and rotation preserves the degree, so $p(R\mathbf r)$ is again harmonic of degree $l$, hence a linear combination of the same $2l+1$ functions. The coefficients define $D^l(R)$. Orthonormality of $Y_{lm}$ on the sphere and invariance of the measure make $D^l$ orthogonal (in the real basis).

Explicitly, with real harmonics normalised to 1 on the sphere,

$$Y_{00} = \tfrac1{\sqrt{4\pi}},\quad Y_1 = \sqrt{\tfrac3{4\pi}}(y,z,x),\quad Y_2 = \sqrt{\tfrac{15}{4\pi}}\Big(xy,\ yz,\ \tfrac{3z^2-1}{2\sqrt3},\ xz,\ \tfrac{x^2-y^2}2\Big).$$

**Addition theorem.** $\sum_mY_{lm}(\hat{\mathbf a})Y_{lm}(\hat{\mathbf b})$ is invariant, because $D^TD = 1$, so it depends only on $x = \hat{\mathbf a}\cdot\hat{\mathbf b}$. As a function of $\hat{\mathbf a}$ it is harmonic of degree $l$ and symmetric around $\hat{\mathbf b}$; the only such function is $P_l(x)$. Setting $\hat{\mathbf a} = \hat{\mathbf b}$ and integrating fixes the constant $\frac{2l+1}{4\pi}$.

:::widget harmonics
:::

:::exercise Vectors, matrices and their irreducible parts
A real $3\times3$ matrix transforms as $M\to RMR^T$, a 9-dimensional representation. Write `decompose(M)` returning its trace part ($l = 0$), antisymmetric part ($l = 1$) and traceless symmetric part ($l = 2$) as three matrices.

```python starter
import numpy as np

def decompose(M):
    return M, 0 * M, 0 * M
```

```python solution
import numpy as np

def decompose(M):
    iso = np.trace(M) / 3 * np.eye(3)
    anti = (M - M.T) / 2
    return iso, anti, (M + M.T) / 2 - iso
```

```python tests
import numpy as np
from mlip import random_rotation
M = np.random.default_rng(0).standard_normal((3, 3)); R = random_rotation(4)
a, b, c = decompose(M); a2, b2, c2 = decompose(R @ M @ R.T)
check_close(a + b + c, M, "the parts add up to M", tol=1e-12)
check(abs(np.trace(c)) < 1e-12 and np.allclose(b, -b.T) and np.allclose(c, c.T), "traces and symmetries are right")
check_close(a2, a, "l = 0 part is invariant", tol=1e-12)
check_close(b2, R @ b @ R.T, "l = 1 part does not mix with the others", tol=1e-12)
w = lambda b: np.array([b[2, 1], b[0, 2], b[1, 0]])
check_close(w(b2), R @ w(b), "the antisymmetric part is an (axial) vector", tol=1e-12)
```

**Line by line.** $9 = 1+3+5$: the product of two vectors contains $l = 0$ (dot product), $l = 1$ (cross product) and $l = 2$. This is the Clebsch–Gordan series $1\otimes1 = 0\oplus1\oplus2$.
:::

## 11.3 Tensor products and Clebsch–Gordan coefficients

The product $u^{(l_1)}_{m_1}v^{(l_2)}_{m_2}$ transforms with $D^{l_1}\otimes D^{l_2}$, a reducible representation:

$$l_1\otimes l_2 = |l_1-l_2|\oplus\dots\oplus(l_1+l_2),\qquad(2l_1+1)(2l_2+1) = \sum_{l=|l_1-l_2|}^{l_1+l_2}(2l+1).$$

The coefficients that carry out the decomposition define the **equivariant product**

$$(u\otimes v)^{(l_3)}_{m_3} = \sum_{m_1m_2}C^{l_3m_3}_{l_1m_1,l_2m_2}\,u^{(l_1)}_{m_1}v^{(l_2)}_{m_2} .$$

**Defining equation.** Equivariance requires for all $R$

$$\sum_{m_1m_2m_3}D^{l_1}_{m_1'm_1}D^{l_2}_{m_2'm_2}D^{l_3}_{m_3'm_3}C_{m_1m_2m_3} = C_{m_1'm_2'm_3'} :$$

$C$ is an eigenvector of $D^{l_1}\otimes D^{l_2}\otimes D^{l_3}$ with eigenvalue 1. By the decomposition above, $l_1\otimes l_2\otimes l_3$ contains the trivial representation exactly once if the triangle rule holds, so $C$ is unique up to a factor. We can compute it with no tables at all: impose the condition for a few random rotations and find the null vector.

```python
import numpy as np
from mlip import coupling, wigner_d, random_rotation, real_sph_harm

C110, C111, C112 = coupling(1, 1, 0), coupling(1, 1, 1), coupling(1, 1, 2)
a, b = np.array([1.0, 2.0, 0.5]), np.array([-0.3, 0.7, 1.1]); yzx = [1, 2, 0]
prod = lambda C: np.einsum("abc,a,b->c", C, a[yzx], b[yzx])
print("1x1 -> 0 is the dot product   :", prod(C110) * np.sqrt(3), " a.b =", a @ b)
print("1x1 -> 1 is the cross product :", np.round(np.abs(prod(C111) * np.sqrt(6)), 6), " |a x b| (y,z,x) =", np.abs(np.cross(a, b)[yzx]))
R = random_rotation(3); D = {l: wigner_d(l, R) for l in range(5)}
worst = 0
for l1 in range(4):
    for l2 in range(4):
        for l3 in range(abs(l1 - l2), min(l1 + l2, 4) + 1):
            C = coupling(l1, l2, l3); worst = max(worst, np.abs(np.einsum("abc,xa,yb,zc->xyz", C, D[l1], D[l2], D[l3]) - C).max())
print("largest violation of the defining equation, all l <= 3:", f"{worst:.1e}")
x = real_sph_harm(np.array([[0.2, -0.5, 0.9]]), 4)[0]; Y = [x[l * l:(l + 1) ** 2] for l in range(5)]
print("Y1 x Y1 -> Y2 parallel to Y2? ratio:", np.round(np.einsum("abc,a,b->c", C112, Y[1], Y[1]) / Y[2], 6))
```

**Cost.** For features up to $l_{max}$ the full tensor product has $O(l_{max}^6)$ terms (three $m$ sums, three $l$ sums), reduced to $O(l_{max}^5)$ by selection rules and to $O(l_{max}^3)$ by the edge-aligned (eSCN) trick of Module 14.

### Parity

O(3) adds inversion $\mathbf r\to-\mathbf r$. $Y_l$ has parity $(-1)^l$. A feature is labelled $(l,p)$: $1o$ is a true vector (force, displacement), $1e$ an axial vector (spin, torque, magnetic field), $0o$ a pseudoscalar. Products multiply parities: $1o\times1o\to1$ gives $1e$ (cross product). An energy must be $0e$. In `e3nn` notation, `128x0e + 128x1o` means 128 scalar and 128 vector channels.

:::quiz multi
Which products can contribute to an energy (type $0e$)?
- [x] $1o\otimes1o$
- [x] $2e\otimes2e$
- [ ] $1o\otimes1e$
- [ ] $1o\otimes2e$
> The l values must be equal to couple to l = 0, and the parities must multiply to even. The dot product of a true vector and an axial vector is a pseudoscalar (0o): it changes sign under inversion.
:::

## 11.4 Which linear layers are allowed? Schur's lemma

Let $W$ be a linear map between features of type $l$ and $l'$ that is equivariant: $WD^l(R) = D^{l'}(R)W$ for all $R$. **Schur's lemma**: if $l\neq l'$ then $W = 0$; if $l = l'$ then $W = w\cdot1$.

*Proof sketch.* The kernel and the image of $W$ are invariant subspaces. Irreducibility means that they are trivial, so $W$ is zero or invertible; invertible requires equal dimension. For $l = l'$, $W-\lambda1$ is also equivariant for any eigenvalue $\lambda$ and not invertible, hence zero. (In the real basis the same holds because the real irreps of SO(3) have odd dimension, so a real eigenvalue exists.)

**Result**: learned weights mix **channels**, never $m$: $h'^{(l)}_{cm} = \sum_{c'}W^{(l)}_{cc'}h^{(l)}_{c'm}$. A bias is allowed only for $l = 0$.

**Nonlinearities.** Applying tanh to each component of a vector breaks equivariance, since $\tanh(Rv)\neq R\tanh(v)$. Allowed are:

- scalars: any function;
- **gates**: $h^{(l)}\to\sigma(s)\,h^{(l)}$ with a scalar feature $s$;
- norms: $h^{(l)}\to\sigma(|h^{(l)}|)\,h^{(l)}/|h^{(l)}|$;
- tensor products of features with themselves.

:::exercise Build and break equivariance
Write `gate(s, v)` for scalars `s` (n, K) and vectors `v` (n, K, 3): return $\tanh(s)$ and $\frac{1}{1+e^{-s}}v$. Also write `mix(v, W)`, the only allowed linear map on vectors.

```python starter
import numpy as np

def gate(s, v):
    return np.tanh(s), np.tanh(v)          # wrong for vectors

def mix(v, W):
    return v
```

```python solution
import numpy as np

def gate(s, v):
    return np.tanh(s), (1 / (1 + np.exp(-s)))[:, :, None] * v

def mix(v, W):
    return np.einsum("nkx,kq->nqx", v, W)
```

```python tests
import numpy as np
from mlip import random_rotation
rng = np.random.default_rng(0); s, v, W = rng.standard_normal((5, 4)), rng.standard_normal((5, 4, 3)), rng.standard_normal((4, 6))
R = random_rotation(9)
a, b = gate(s, v); a2, b2 = gate(s, v @ R.T)
check_close(b2, b @ R.T, "gated vectors rotate with the input", tol=1e-12)
check_close(a2, a, "scalars do not change", tol=1e-12)
check(mix(v, W).shape == (5, 6, 3), "mixing maps 4 channels to 6 and keeps the 3 components")
check_close(mix(v @ R.T, W), mix(v, W) @ R.T, "channel mixing commutes with rotations", tol=1e-12)
```

**Line by line.** Rotations act on the last axis; weights act on the channel axis; the two operations commute because they touch different indices. The gate multiplies all three components by the same invariant number.
:::

## 11.5 Why equivariant features help

1. **Expressiveness.** Two messages carrying vectors can be combined to give the angle between their directions. Distances and angles two bonds away (dihedrals) are available with only pair-wise sums. The hexagon and the two triangles of Module 10 differ in $\sum_j\hat{\mathbf r}_{ij}$: 1 for the 120° angles of the hexagon, $\sqrt3$ for the 60° angles of the triangle.
2. **Data efficiency.** Observed learning curves are steeper: NequIP needed up to three orders of magnitude fewer structures than some invariant models for comparable accuracy (Batzner et al., 2022).
3. **Tensor outputs.** Dipoles, polarisabilities, Born charges, Hamiltonian blocks and spin torques can be predicted with the right transformation law.

**The Cartesian route.** Instead of $Y_{lm}$, use tensors $\hat r^\alpha\hat r^\beta\cdots$ and contract indices (MTP, PaiNN, TensorNet, CACE, HotPP, TACE). For $l\le2$ this is simple and fast. A Cartesian tensor of rank $\nu$ has $3^\nu$ components but only $2\nu+1$ belong to $l = \nu$; removing the traces gives irreducible Cartesian tensors.

**Is equivariance necessary?** Unconstrained models (ORB, PET) learn approximate symmetry from data augmentation and large training sets. They are fast and accurate, and the small residual anisotropy must be checked for the property of interest (Module 14).

## Applicability in 2D and 3D

- The symmetry group of the energy is O(3) for every system, including layers. A monolayer in a vacuum is just a structure; its lower symmetry (a layer group) appears by itself.
- In a flat sheet, $z$-odd features ($Y_{lm}$ with $l+m$ odd) vanish by the mirror plane $\sigma_h$ and become nonzero when the sheet ripples. Equivariant features therefore respond **linearly** to out-of-plane displacement, where distances and in-plane angles respond only quadratically. This is a real advantage for flexural modes and buckled or Janus layers.

```python
import numpy as np
from mlip import graphene, neighbors, scatter
s = graphene(n=3); r = []
for h in (0.0, 0.05, 0.10):
    p = s.pos.copy(); p[0, 2] += h; i, j, D, d = neighbors(s.copy(pos=p), 1.7)
    V = scatter(i, D / d[:, None], len(s)); r.append((h, 3 * 1.0 - 0, d[i == 0].sum(), V[0, 2]))
print("height (A)   sum of bond lengths   z-component of the vector feature")
for h, _, L, vz in r: print(f"{h:8.2f} {L:16.5f} {vz:22.5f}")
```

:::quiz single
An atom of graphene moves 0.05 Å out of the plane. How do its features change to leading order?
- [ ] Bond lengths and vector features both change linearly
- [x] Bond lengths change quadratically, the z component of the vector feature linearly
- [ ] Nothing changes, by symmetry
- [ ] Only scalar features change
> r = √(d² + h²) ≈ d + h²/2d, but Σ r̂_z = −3h/d. The energy remains even in h, since it is built from products of two such components.
:::

## Review quiz

:::quiz single
The dimension of the l = 4 irreducible representation of SO(3) is
- [ ] 5
- [ ] 16
- [ ] 4
- [x] 9
> 2l + 1.
:::

:::quiz single
$1\otimes2$ decomposes into
- [ ] $0\oplus1\oplus2$
- [ ] $3$
- [ ] $1\oplus3$
- [x] $1\oplus2\oplus3$
> |1−2| ≤ l ≤ 3; dimensions 3·5 = 15 = 3+5+7.
:::

:::quiz multi
Which operations preserve equivariance of a vector feature?
- [ ] Adding a constant vector
- [x] Multiplying by a scalar feature
- [ ] Applying tanh to each component
- [x] Mixing channels linearly
> A constant vector does not rotate; componentwise tanh does not commute with rotations.
:::

:::quiz single
A magnetic moment is of type
- [ ] 0o
- [ ] 2e
- [ ] 1o
- [x] 1e
> It is axial: it does not change sign under inversion.
:::

:::quiz single
Schur's lemma implies that learned weights in equivariant layers
- [ ] act on m only
- [ ] are orthogonal
- [ ] vanish for l = 0
- [x] act on channels only
> A map commuting with an irreducible representation is a multiple of the identity.
:::

## Challenge questions

1. **Count.** Decompose $2\otimes2$ and check dimensions. Which parts are symmetric under exchange of the two factors?

:::answer Answer
$2\otimes2 = 0\oplus1\oplus2\oplus3\oplus4$: $1+3+5+7+9 = 25$. Even $l$ (0, 2, 4; 15 components) are symmetric, odd $l$ (1, 3; 10 components) antisymmetric. If both factors are the same feature in the same channel, the odd parts vanish, as $\mathbf a\times\mathbf a = 0$.
:::

2. **Forces from invariance.** An invariant model already gives equivariant forces. So why use equivariant features?

:::answer Answer
Equivariance of the output is guaranteed in both cases. The difference is in what intermediate features can represent. Invariant messages lose the relative orientation between the environments of atoms $i$ and $j$; equivariant messages keep it. The latter gives richer functions of the geometry with the same number of layers, and in practice much better data efficiency.
:::

**Read next.** Thomas et al., "Tensor field networks", arXiv:1802.08219. Geiger and Smidt, "e3nn", arXiv:2207.09453. Zee, *Group Theory in a Nutshell for Physicists*, part IV. Bronstein et al., "Geometric deep learning", arXiv:2104.13478.
