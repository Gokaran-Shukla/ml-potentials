---
title: "The Atomic Cluster Expansion"
part: Part II · Descriptors, Kernels and Linear Models
focus: ★★★ Essential
time: 8 h
summary: The unifying theory. A complete many-body basis, the density trick derived and tested, rotational symmetrisation with coupling coefficients, how earlier descriptors are special cases, completeness and degenerate environments, nonlinear ACE and PACE. Project - a linear ACE for silicon with increasing correlation order.
---

The atomic cluster expansion (ACE; Drautz, 2019) writes down **all** symmetric functions of an environment, ordered by body order, and evaluates them at a cost that is linear in the number of neighbours. SNAP, SOAP, MTP and symmetry functions are special cases, and MACE and GRACE are built on it.

## 8.1 A complete one-particle basis

Collect the state of one neighbour in $x_j = (\mathbf r_{ij},Z_j)$ and choose

$$\phi_v(x) = R_{nl}(r)\,Y_l^m(\hat{\mathbf r})\,\delta_{zZ_j},\qquad v = (z,n,l,m).$$

Any function of $\nu$ neighbours can be expanded in products $\phi_{v_1}(x_{j_1})\cdots\phi_{v_\nu}(x_{j_\nu})$, because products of complete bases are complete. The energy of atom $i$ is

$$\varepsilon_i = \sum_{\nu}\frac1{\nu!}\sum_{j_1\neq j_2\neq\dots\neq j_\nu}\sum_{v_1\dots v_\nu}\tilde c_{v_1\dots v_\nu}\prod_{t=1}^\nu\phi_{v_t}(x_{j_t}).$$

This has the exponential cost $n^\nu$.

## 8.2 The density trick

**Step 1: allow repeated neighbours.** Replace the restricted sum over distinct $j$ by an unrestricted one. For $\nu = 2$:

$$\sum_{j\neq k}\phi_v(x_j)\phi_w(x_k) = \sum_{jk}\phi_v(x_j)\phi_w(x_k)-\sum_j\phi_v(x_j)\phi_w(x_j).$$

The self-interaction term is a function of one neighbour, a two-body term, already contained in the $\nu = 1$ expansion. In general, removing self-interactions changes only the coefficients of *lower* order. So for a complete basis the unrestricted sum is just as good: only the coefficients change, $\tilde c\to c$.

**Step 2: factorise.** The unrestricted sum of a product is a product of sums:

$$\boxed{\;\sum_{j_1\dots j_\nu}\prod_t\phi_{v_t}(x_{j_t}) = \prod_{t=1}^\nu A_{i,v_t},\qquad A_{i,v} = \sum_j\phi_v(x_j)\;}$$

$A_{iv}$ is the **atomic base**, the projection of the neighbour density on the basis. Computing it costs $n\times$(basis size), once; every higher body order needs only products of these numbers.

:::widget densitytrick
:::

**Step 3: average over rotations.** Products $\mathbf A = \prod_tA_{v_t}$ are not invariant. Under a rotation each factor mixes its $m$ index with $D^l$. The invariant combinations are

$$B_{\mathbf n\mathbf l q} = \sum_{m_1\dots m_\nu}\mathcal C^{\mathbf l q}_{m_1\dots m_\nu}\prod_tA_{n_tl_tm_t},$$

where $\mathcal C$ couples $l_1,\dots,l_\nu$ to total angular momentum 0. For low orders:

- $\nu = 1$: only $l = 0$. $B_n = A_{n00}$.
- $\nu = 2$: $l_1 = l_2$, $\mathcal C\propto(-1)^m\delta_{m_1,-m_2}$. $B_{nn'l} = \sum_m(-1)^mA_{nlm}A_{n'l,-m}$, the **power spectrum**.
- $\nu = 3$: triangle rule and Wigner 3j symbol, the **bispectrum**.
- $\nu\ge4$: chains of Clebsch–Gordan coefficients through intermediate momenta $L$; the label $q$ counts the independent ways.

**Why this projection is complete.** The group average $\mathcal P = \int d\hat R\,D^{l_1}(\hat R)\otimes\dots\otimes D^{l_\nu}(\hat R)$ is a projector onto the invariant subspace: $\mathcal P^2 = \mathcal P$ because the Haar measure is invariant under shifts, and $D(\hat S)\mathcal P = \mathcal P$. The rows of $\mathcal C$ are an orthonormal basis of its range. Inversion symmetry keeps only $\sum l_t$ even.

**Model**: linear ACE is $\varepsilon_i = \sum_{\nu}\sum_{\mathbf n\mathbf lq}c^{(\nu)}_{\mathbf n\mathbf lq}B^{(\nu)}_{i\mathbf n\mathbf lq}$.

:::exercise The density trick, tested
Write `three_body_direct(phi)` and `three_body_trick(phi)` for an array `phi[j, v]` of basis values, both returning the matrix $T_{vw} = \sum_{j\neq k}\phi_{jv}\phi_{kw}$, the first with an explicit double loop and the second from $A_v = \sum_j\phi_{jv}$ and the self-interaction correction.

```python starter
import numpy as np

def three_body_direct(phi):
    return np.zeros((phi.shape[1],) * 2)

def three_body_trick(phi):
    return np.ones((phi.shape[1],) * 2)
```

```python solution
import numpy as np

def three_body_direct(phi):
    n, K = phi.shape
    T = np.zeros((K, K))
    for j in range(n):
        for k in range(n):
            if j != k:
                T += np.outer(phi[j], phi[k])
    return T

def three_body_trick(phi):
    A = phi.sum(0)
    return np.outer(A, A) - phi.T @ phi
```

```python tests
import numpy as np
phi = np.random.default_rng(0).standard_normal((25, 6))
a, b = three_body_direct(phi), three_body_trick(phi)
check(np.abs(a).max() > 1, "the direct sum is not zero")
check_close(a, b, "one sum over neighbours reproduces the double sum", tol=1e-9)
```

**Line by line.** `np.outer(A, A)` contains all pairs including $j = k$; `phi.T @ phi` is exactly the sum of the diagonal terms. In a full ACE this subtraction is unnecessary, because the diagonal terms are two-body functions already present in the basis.
:::

:::quiz single
Why can self-interaction terms ($j_1 = j_2$) be kept in ACE?
- [ ] They are numerically small
- [x] They are functions of fewer neighbours, already contained in the lower-order part of the expansion, so only coefficients change
- [ ] They vanish by symmetry
- [ ] They describe the electron self-interaction error of DFT
> This argument needs a basis that is complete enough at lower orders. With a small basis, keeping or removing self-interactions gives slightly different models.
:::

## 8.3 Everything is ACE

| Model | In ACE language |
|---|---|
| Pair potential, UF2 | $\nu = 1$, linear |
| EAM | $\nu = 1$ with a nonlinear function: $F(A_{000})$ |
| $G^2$, $G^5$ symmetry functions | $\nu = 1,2$ with Gaussian radial functions and $(1\pm\cos\theta)^\zeta$ expanded in $P_l$ |
| SOAP power spectrum | $\nu = 2$ |
| SNAP | $\nu = 3$ in a hyperspherical basis |
| MTP | All $\nu$, Cartesian basis |
| NEP | $\nu = 1$–4 invariants into a neural network |
| MACE | Equivariant $\nu = 3$ products inside message passing |

**Size of the basis.** With $K$ one-particle functions the number of symmetric products of order $\nu$ is $\binom{K+\nu-1}\nu$. Choose the basis by total polynomial degree, $\sum_t(n_t+wl_t)\le D_{max}(\nu)$, with $D_{max}$ decreasing with $\nu$, and by priors that penalise rough functions.

## 8.4 Is a finite body order enough? Degenerate environments

Three-body descriptors are not injective: Pozdnyakov et al. (2020) gave pairs of environments that differ but share all distances and angles from the centre as an unordered list. The simplest construction puts four neighbours at equal distance on a circle at angles $\{0,\alpha,\beta,\dots\}$ such that the *multiset of angle differences* is the same for two different sets (homometric sets, known from crystallography's phase problem).

```python
import numpy as np
from itertools import combinations
# two different sets of directions on a circle with the same multiset of pairwise angles (units of 2 pi / 8)
A, B = [0, 1, 3, 4], [0, 1, 2, 5]
ang = lambda S: sorted(min((a - b) % 8, (b - a) % 8) for a, b in combinations(S, 2))
print("pair angles A:", ang(A)); print("pair angles B:", ang(B))
v = lambda S: np.exp(2j * np.pi * np.array(S) / 8)
p2 = lambda S: np.array([abs((v(S) ** l).sum()) ** 2 for l in range(6)])                                 # |A_l|^2, three-body
b3 = lambda S: np.array([((v(S) ** l).sum() * (v(S) ** k).sum() * np.conj((v(S) ** (l + k)).sum())).real for l in range(1, 4) for k in range(l, 4)])
print("largest difference, 3-body invariants |A_l|^2        :", round(np.abs(p2(A) - p2(B)).max(), 12))
print("largest difference, 4-body invariants A_l A_k A*_l+k  :", round(np.abs(b3(A) - b3(B)).max(), 3))
```

Any function of the three-body invariants, including the deepest network, gives both environments the same atomic energy. Four-body terms separate them. Other atoms' environments also differ, which is why three-body models work better in practice than this example suggests.

:::quiz multi
Two different neighbour shells have identical three-body descriptors around atom $i$. Which statements follow?
- [x] No regression on top of these descriptors can give the two shells different $\varepsilon_i$
- [ ] Their DFT energies must be equal
- [x] A four-body invariant can distinguish them (in this example)
- [x] Descriptors of the *neighbouring* atoms may still distinguish the structures
> Equality of descriptors is a property of the representation, not of physics.
:::

## 8.5 Nonlinear ACE and efficient evaluation

**Finnis–Sinclair embedding.** Compute $P$ linear expansions $\varphi_i^{(p)}$ and combine: $\varepsilon_i = \varphi^{(1)}_i-\sqrt{\varphi^{(2)}_i}$, or in general $\varepsilon_i = \mathcal F(\varphi^{(1)}_i,\dots,\varphi_i^{(P)})$. The square root adds unlimited body order at almost no cost and works well for metals.

**Forces.** With $\omega_{iv} = \partial\varepsilon_i/\partial A_{iv}$ (obtained by the chain rule through the products), $\mathbf g_{ij} = \sum_v\omega_{iv}\nabla\phi_v(\mathbf r_{ij})$: another single sum over neighbours.

**Recursion.** Products of order $\nu$ are formed from stored products of lower order, one multiplication each. PACE (Lysogorskiy et al., 2021) reaches about 0.1 ms/atom on one core with near-GAP accuracy. Codes: `pacemaker`, `ACEpotentials.jl`, and LAMMPS `pair_style pace`.

## Applicability in 2D and 3D

- **3D**: the best accuracy per CPU second among local models: Cu, Al–Li, carbon (diamond, graphite, amorphous), Mg, alloys.
- **2D**: a carbon ACE (Qamar et al., 2023) covers graphene, nanotubes, graphite and defects in one potential. Low-dimensional structures need more angular resolution: raise $l_{max}$ for $\nu = 1$–2 and add configurations with curvature. Use a separate long-range pair term for interlayer binding.
- **Data**: linear ACE with a good prior trains well on 100–1000 structures.

## Plan your project: body order of silicon

Fit linear models with increasing correlation order to Stillinger–Weber silicon and measure what each order adds.

**What to build.** (1) $\nu = 1$: `power_spectrum` two-body part. (2) $\nu = 1,2$: with $l_{max} = 0$ to 4. (3) A nonlinear readout for comparison. (4) A table of force errors versus number of coefficients.

**Plan before you code.** The Stillinger–Weber angular term is $h(r)h(r')(\cos\theta-\cos\theta_0)^2$. Which $l$ values does it contain? What do you expect beyond $l = 2$?

:::answer Full solution with line-by-line explanation
```python
import numpy as np
from mlip import diamond, rattle, StillingerWeber, power_spectrum, design_matrix, targets, ridge, LinearPotential, rmse

pot = StillingerWeber()
make = lambda k: rattle(diamond(5.431 * (1 + 0.03 * np.sin(k))), 0.12, seed=k)
train, test = [make(k) for k in range(40)], [make(500 + k) for k in range(15)]
Fref = np.concatenate([pot.compute(s)[1].ravel() for s in test])
print(f"spread of forces {1000 * Fref.std():.0f} meV/A\n  model                      coefficients   force RMSE (meV/A)")
def run(name, n_max, l_max, n3):
    desc = lambda s, grad=True: power_spectrum(s, 4.0, n_max, max(l_max, 0), grad=grad, n3=n3)
    A, y = design_matrix(train, desc, w_e=5.0), targets(train, pot, w_e=5.0)
    m = LinearPotential(desc, ridge(A, y, 1e-7))
    e = rmse(np.concatenate([m.compute(s)[1].ravel() for s in test]), Fref)
    print(f"  {name:26s} {A.shape[1]:8d} {1000 * e:14.1f}")
    return m
run("nu = 1 (pair), 8 radial", 8, -1, 0) if False else None
from mlip import neighbors, bessel, dbessel, scatter
def pair_desc(s, grad=True):
    i, j, D, d = neighbors(s, 4.0); n = len(s); g, dg = bessel(d, 8, 4.0), dbessel(d, 8, 4.0); G = scatter(i, g, n)
    dG = np.zeros((n, 8, n, 3)); v = dg[:, :, None] * (D / d[:, None])[:, None, :]; k = np.arange(8)[None]
    np.add.at(dG, (i[:, None], k, j[:, None]), v); np.add.at(dG, (i[:, None], k, i[:, None]), -v)
    return G, dG
A, y = design_matrix(train, pair_desc, w_e=5.0), targets(train, pot, w_e=5.0); m = LinearPotential(pair_desc, ridge(A, y, 1e-7))
print(f"  {'nu = 1 (pair)':26s} {A.shape[1]:8d} {1000 * rmse(np.concatenate([m.compute(s)[1].ravel() for s in test]), Fref):14.1f}")
for l in range(5):
    run(f"nu = 1, 2 with l <= {l}", 8, l, 5)
```

**Two-body model.** It reaches a large error that no extra radial function can reduce.

**Angular channels.** $(\cos\theta-\cos\theta_0)^2$ is a polynomial of degree 2 in $\cos\theta$, so it contains exactly $l = 0,1,2$. The error drops sharply up to $l = 2$ and then stays flat: higher channels only add noise. For real silicon the error would continue to fall, because the DFT surface has all angular momenta and body orders.

**What remains** at $l = 2$ is radial: the function $h(r)$ has an essential singularity at its cutoff, which eight Bessel functions with a different cutoff approximate but do not match.
:::

## Review quiz

:::quiz single
The density trick turns a sum over ν-tuples of neighbours into
- [ ] an integral over rotations
- [ ] a sum over k-points
- [x] a product of ν single sums
- [ ] a matrix inversion
> This is why ACE scales linearly with the number of neighbours.
:::

:::quiz single
For ν = 2, coupling to total L = 0 requires
- [x] $l_1=l_2$
- [ ] $l_1=0$
- [ ] $l_1+l_2=1$
- [ ] odd $l_1$
> Only equal angular momenta couple to zero.
:::

:::quiz multi
Which models are contained in the ACE framework?
- [x] Pair potentials
- [x] SNAP
- [ ] Ewald summation
- [x] SOAP power spectrum
> Ewald is non-local; the others are truncations of the cluster expansion.
:::

:::quiz single
Homometric neighbour shells show that
- [x] three-body invariants do not determine an environment uniquely
- [ ] DFT is wrong
- [ ] four-body terms vanish
- [ ] neural networks are universal
> They are the atomistic version of the phase problem.
:::

:::quiz single
In Finnis–Sinclair type ACE, the square root
- [x] introduces contributions of all body orders cheaply
- [ ] removes angular terms
- [ ] fixes the lattice constant
- [ ] makes the energy linear
> Expanding the root in powers of the density gives all orders.
:::

## Challenge questions

1. **Count invariants.** For $\nu = 2$ with 4 radial functions and $l\le3$, how many invariants are there for one element? For two elements?

:::answer Answer
One element: pairs $(n\le n')$: $4\cdot5/2 = 10$, times 4 values of $l$: 40. Two elements: the radial index becomes $(z,n)$ with 8 values, $8\cdot9/2 = 36$, times 4: 144, and a separate set of coefficients for each central element.
:::

2. **Why does EAM fit in $\nu = 1$ although it is many-body?**

:::answer Answer
The atomic base $A_{000}$ is linear in the density ($\nu = 1$), and the nonlinear function $F$ is applied afterwards. Expanding $F$ in powers of $A_{000}$ gives all orders $A_{000}^\nu$, that is all body orders but only with $l = 0$. Correlation order of the *features* and body order of the *energy* are different things once a nonlinearity is present.
:::

**Read next.** Drautz, *Phys. Rev. B* 99, 014104 (2019). Dusson et al., *J. Comput. Phys.* 454, 110946 (2022). Lysogorskiy et al., *npj Comput. Mater.* 7, 97 (2021). Pozdnyakov et al., *Phys. Rev. Lett.* 125, 166001 (2020). Qamar et al., *J. Chem. Theory Comput.* 19, 5151 (2023).
