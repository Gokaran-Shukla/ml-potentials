---
title: "Behler–Parrinello Networks and Symmetry Functions"
part: Part II · Descriptors, Kernels and Linear Models
focus: ★★★ Essential
time: 7 h
summary: The first scalable neural-network potential, derived completely. Radial and angular symmetry functions and their gradients, the atomic network, backpropagation for energies, the explicit parameter gradient of the force loss, feature scaling and selection, element handling, ANI and later generations. Project - train a neural-network potential for silicon from scratch on energies and forces, with every gradient written by hand.
---

In 2007 Behler and Parrinello combined three ideas that still define the field: a sum of atomic energies, a **descriptor** that makes each local environment invariant, and one small neural network per element. High-dimensional neural-network potentials (HDNNP) are implemented in n2p2, RuNNer, AENet, AMP, TorchANI and others.

## 4.1 Why not feed coordinates to a network?

A network $E(\mathbf r_1,\dots,\mathbf r_N)$ has a fixed number of inputs, changes its value when identical atoms are swapped, and must learn from data that rotating a crystal does nothing. The fix is a map $\mathcal N_i\to\mathbf G_i\in\mathbb R^K$ of fixed length $K$ that is invariant by construction. Permutation invariance comes from **summing** over neighbours, rotation and translation invariance from using only distances and angles.

## 4.2 The symmetry functions

**Radial**: a smeared count of neighbours at distance $R_s$,

$$G_i^2 = \sum_je^{-\eta(r_{ij}-R_s)^2}f_c(r_{ij}).$$

**Angular**, narrow ($G^4$) and wide ($G^5$):

$$G_i^4 = 2^{1-\zeta}\sum_{j<k}(1+\lambda\cos\theta_{jik})^\zeta e^{-\eta(r_{ij}^2+r_{ik}^2+r_{jk}^2)}f_c(r_{ij})f_c(r_{ik})f_c(r_{jk}),$$

$$G_i^5 = 2^{1-\zeta}\sum_{j<k}(1+\lambda\cos\theta_{jik})^\zeta e^{-\eta(r_{ij}^2+r_{ik}^2)}f_c(r_{ij})f_c(r_{ik}).$$

- $\lambda = \pm1$ puts the maximum at $\theta = 0$ or $180°$; $\zeta$ sets the angular resolution. The prefactor $2^{1-\zeta}$ keeps the maximum value of order one: at $\cos\theta = 1$, $2^{1-\zeta}2^\zeta = 2$.
- The width follows from $(1+\cos\theta)^\zeta = 2^\zeta\cos^{2\zeta}(\theta/2)\approx2^\zeta e^{-\zeta\theta^2/4}$, a Gaussian of width $\sqrt{2/\zeta}$ radians.

**A systematic radial set**: centres $R_s$ on a uniform grid from $r_{min}$ to $r_c$ with spacing $\Delta$ and $\eta = 1/(2\Delta^2)$, so that neighbouring Gaussians cross halfway at $e^{-1/8}\approx0.88$ of their maximum.

:::widget acsf
:::

### Gradients

With $\mathbf r_{ij} = \mathbf r_j-\mathbf r_i$, $\hat{\mathbf r}_{ij} = \mathbf r_{ij}/r_{ij}$:

$$\frac{\partial G^2_i}{\partial\mathbf r_{ij}} = e^{-\eta(r_{ij}-R_s)^2}\big[f_c'(r_{ij})-2\eta(r_{ij}-R_s)f_c(r_{ij})\big]\hat{\mathbf r}_{ij} .$$

For angular terms we need the derivative of $c = \cos\theta_{jik} = \hat{\mathbf r}_{ij}\cdot\hat{\mathbf r}_{ik}$. Since $\partial\hat r^\beta/\partial r^\alpha = (\delta_{\alpha\beta}-\hat r^\alpha\hat r^\beta)/r$,

$$\boxed{\;\frac{\partial\cos\theta_{jik}}{\partial\mathbf r_{ij}} = \frac{\hat{\mathbf r}_{ik}-\cos\theta_{jik}\,\hat{\mathbf r}_{ij}}{r_{ij}}\;}$$

This vector is perpendicular to $\hat{\mathbf r}_{ij}$: moving $j$ along the bond does not change the angle. The product rule on $A(c)\,h(r_{ij})h(r_{ik})$ then gives

$$\frac{\partial G^5}{\partial\mathbf r_{ij}} = 2^{1-\zeta}\sum_k\Big[A(c)h'(r_{ij})h(r_{ik})\,\hat{\mathbf r}_{ij}+A'(c)h(r_{ij})h(r_{ik})\,\frac{\hat{\mathbf r}_{ik}-c\,\hat{\mathbf r}_{ij}}{r_{ij}}\Big],$$

with $A = (1+\lambda c)^\zeta$ and $A' = \lambda\zeta(1+\lambda c)^{\zeta-1}$. The library function `mlip.acsf` is exactly this.

:::exercise The derivative of an angle
Write `dcos(a, b)` that returns $c = \cos$ of the angle between vectors `a` and `b`, and its gradients with respect to `a` and `b`.

```python starter
import numpy as np

def dcos(a, b):
    c = 0.0
    return c, np.zeros(3), np.zeros(3)
```

```python solution
import numpy as np

def dcos(a, b):
    ra, rb = np.linalg.norm(a), np.linalg.norm(b)
    ua, ub = a / ra, b / rb
    c = ua @ ub
    return c, (ub - c * ua) / ra, (ua - c * ub) / rb
```

```python tests
import numpy as np
a, b = np.array([1.0, 0.4, -0.2]), np.array([-0.3, 1.2, 0.7])
c, ga, gb = dcos(a, b)
h = 1e-6
na = [(dcos(a + d, b)[0] - dcos(a - d, b)[0]) / (2 * h) for d in h * np.eye(3)]
check_close(c, a @ b / np.linalg.norm(a) / np.linalg.norm(b), "value of the cosine")
check(np.linalg.norm(ga) > 0.1, "the gradient is not zero")
check_close(ga, na, "gradient with respect to a", tol=1e-7)
check_close([ga @ a, gb @ b], [0, 0], "each gradient is perpendicular to its own vector", tol=1e-12)
```

**Line by line.** The projector $1-\hat a\hat a^T$ removes the component along $a$, and the factor $1/r_a$ says that a distant atom must move further to change the angle.
:::

## 4.3 The atomic network

With one hidden layer of $H$ units,

$$\varepsilon_i = \sum_{h=1}^Ha_h\,\phi\Big(\underbrace{\sum_kW_{hk}G_{ik}+b_h}_{z_{ih}}\Big)+c,\qquad E = \sum_i\varepsilon_i .$$

**Forces.** $\mathbf F_l = -\sum_{i,k}D_{ik}\,\partial G_{ik}/\partial\mathbf r_l$ with

$$D_{ik}\equiv\frac{\partial\varepsilon_i}{\partial G_{ik}} = \sum_ha_h\phi'(z_{ih})W_{hk} .$$

**Energy-loss gradients** (one structure, $\Delta E = E-E^{DFT}$, loss $\frac12w_E\Delta E^2$): $\partial E/\partial a_h = \sum_i\phi(z_{ih})$, $\partial E/\partial b_h = \sum_ia_h\phi'(z_{ih})$, $\partial E/\partial W_{hk} = \sum_ia_h\phi'(z_{ih})G_{ik}$, each multiplied by $w_E\Delta E$.

**Force-loss gradients** (loss $\frac12w_F\sum_l|\Delta\mathbf F_l|^2$). Define the contraction of force errors with descriptor gradients, a fixed array during this step,

$$Q_{ik} = \sum_l\Delta\mathbf F_l\cdot\frac{\partial G_{ik}}{\partial\mathbf r_l},\qquad\text{so}\quad d\mathcal L_F = -w_F\sum_{ik}Q_{ik}\,dD_{ik} .$$

With $s_{ih} = \sum_kQ_{ik}W_{hk}$, differentiate $\sum_{ik}Q_{ik}D_{ik} = \sum_{ih}a_h\phi'(z_{ih})s_{ih}$:

$$\begin{aligned}
\partial\mathcal L_F/\partial a_h &= -w_F\sum_i\phi'(z_{ih})\,s_{ih}\\
\partial\mathcal L_F/\partial b_h &= -w_F\sum_ia_h\phi''(z_{ih})\,s_{ih}\\
\partial\mathcal L_F/\partial W_{hk} &= -w_F\sum_ia_h\big[\phi''(z_{ih})\,s_{ih}\,G_{ik}+\phi'(z_{ih})\,Q_{ik}\big]
\end{aligned}$$

The last line has two terms because $W$ appears twice in $D$: inside $\phi'$ and as the outer factor. These formulas are what "double backward" computes automatically for deep networks. $\phi''$ appears explicitly: this is the reason for smooth activations.

:::quiz multi
Which statements about the force-loss gradient of a Behler–Parrinello network are correct?
- [x] It contains the second derivative φ″ of the activation
- [x] The matrix ∂G/∂r can be computed once and reused in every epoch
- [ ] It does not depend on the hidden weights W
- [x] W enters twice, so its gradient has two terms
> Descriptors are fixed functions of the geometry, so G and ∂G/∂r can be stored. This is the main training-speed advantage of fixed-descriptor models over message-passing networks.
:::

## 4.4 Practicalities

- **Scaling.** Centre and scale each feature over the training set, $\tilde G_k = (G_k-\mu_k)/s_k$. Without this, features with large variance dominate and training stalls. Forces must use $\partial\tilde G = \partial G/s_k$.
- **Selecting symmetry functions.** Generate a large pool, then choose by CUR decomposition or farthest-point sampling on the feature matrix: pick columns that are not linear combinations of those already chosen.
- **Elements.** $G^2$ is computed per neighbour element, $G^4$ per element pair. The number of functions grows as $N_{el}(N_{el}+1)/2$. **Weighted ACSF** multiplies each term by a function of the neighbour's atomic number, keeping the length constant at the price of ambiguity.
- **Extrapolation warning.** Store the minimum and maximum of each feature. When a feature leaves this range during MD, the model extrapolates. n2p2 reports these "extrapolation warnings".

**ANI** (Smith, Isayev, Roitberg, 2017) modified the angular function to $e^{-\eta(\bar r-R_s)^2}$ with $\bar r = (r_{ij}+r_{ik})/2$ and shifted angles $\cos(\theta-\theta_s)$, and trained on millions of organic molecules. ANI-1ccx adds transfer learning to coupled-cluster data.

**Four generations** (Behler, 2021): 1G low-dimensional; 2G HDNNP, local; 3G adds local charges and Ewald electrostatics; 4G adds global charge equilibration (Module 16).

## 4.5 Applicability in 2D and 3D

- **3D**: reliable for elements and few-component compounds (Si, Cu, ZnO, water, Cu/ZnO interfaces) with thousands of structures. Beyond 4–5 elements the descriptor count grows too fast.
- **2D**: three-body angular functions distinguish a flat from a buckled sheet only in second order of the height. Include large-$\zeta$ functions with $\lambda = -1$ near 120° and 180°, and train with explicitly rippled and bent structures. For heterostructures, include $R_s$ centres in the gap (3–7 Å).
- **Speed**: about $10^{-5}$–$10^{-4}$ s/atom/step on a CPU core, much faster than graph networks.

:::quiz single
Why are angular functions needed at all for graphene?
- [ ] Because graphene has two atoms per cell
- [x] Radial functions alone cannot separate environments with the same distances and different angles, and give the wrong shear and bending response
- [ ] Because carbon is light
- [ ] To enforce permutation symmetry
> The sum over neighbours already gives permutation symmetry. A purely radial descriptor of nearest neighbours is blind to angle changes at fixed bond length.
:::

## Plan your project: a neural-network potential for silicon from scratch

Train a Behler–Parrinello network on Stillinger–Weber "fake DFT" data for 8-atom silicon cells with random displacements and volume changes.

**What to build.** (1) Training and test structures. (2) Precomputed `G` and `dG`, scaled. (3) The network with the gradients derived in section 4.3. (4) Adam training. (5) Test errors, and a comparison with an energy–volume curve.

**Plan before you code.** Which array shapes do you need so that no Python loop over atoms is left? How will you verify the hand-written gradient before training?

**Milestones.** Gradient check to 6 digits; force error below 10 % of the force spread; correct equilibrium volume.

:::answer Full solution with line-by-line explanation
```python
import numpy as np
from mlip import diamond, rattle, StillingerWeber, acsf, rmse

pot = StillingerWeber(); rng = np.random.default_rng(0)
desc = lambda s: acsf(s, 4.4, etas=(2.0,), shifts=(2.0, 2.4, 2.8, 3.2, 3.8), zetas=(1, 2, 4, 8), lambdas=(1, -1), eta3=0.05)
make = lambda k: rattle(diamond(5.431 * (1 + 0.04 * np.random.default_rng(k).uniform(-1, 1))), 0.12, seed=k)
data = [make(k) for k in range(200)]
Gs, dGs = zip(*[desc(s) for s in data]); G, dG = np.array(Gs), np.array(dGs)       # (S, n, K), (S, n, K, n, 3)
lab = [pot.compute(s) for s in data]; E = np.array([l[0] for l in lab]); F = np.array([l[1] for l in lab])
tr, te = slice(0, 160), slice(160, 200); n = G.shape[1]
mu, sd = G[tr].mean((0, 1)), G[tr].std((0, 1)); G = (G - mu) / sd; dG = dG / sd[None, None, :, None, None]
e0 = E[tr].mean() / n; K, H = G.shape[2], 16
p = [rng.standard_normal(H) * 0.3, rng.standard_normal((H, K)) / np.sqrt(K), rng.standard_normal(H) * 0.5, np.zeros(1)]
wE, wF = 5.0, 1.0

def forward(p, G, dG):
    a, W, b, c = p
    z = G @ W.T + b; t = np.tanh(z); t1 = 1 - t * t                                 # phi, phi'
    en = (t @ a).sum(1) + n * (c[0] + e0)
    D = (a * t1) @ W                                                                # d eps_i / d G_ik
    fo = -np.einsum("sik,sikla->sla", D, dG)
    return en, fo, (t, t1)

def loss_grad(p, G, dG, E, F):
    a, W, b, c = p; S = len(E)
    en, fo, (t, t1) = forward(p, G, dG)
    dE, dF = (en - E) / n, fo - F
    we, wf = wE / S / n, wF / (S * 3 * n)
    L = 0.5 * wE / S * (dE ** 2).sum() + 0.5 * wf * (dF ** 2).sum()
    t2 = -2 * t * t1                                                                # phi''
    Q = np.einsum("sla,sikla->sik", dF, dG); q = Q @ W.T                            # contraction with force errors
    ue = (we * dE)[:, None, None]
    ga = (ue * t).sum((0, 1)) - wf * (t1 * q).sum((0, 1))
    r = ue * a * t1 - wf * a * t2 * q
    gb = r.sum((0, 1))
    gW = np.einsum("sih,sik->hk", r, G) - wf * np.einsum("sih,sik->hk", a * t1, Q)
    return L, [ga, gW, gb, np.array([(we * dE).sum() * n])]

# 1. gradient check
L, g = loss_grad(p, G[tr], dG[tr], E[tr], F[tr]); W = p[1]; h = 1e-5
W[2, 3] += h; Lp = loss_grad(p, G[tr], dG[tr], E[tr], F[tr])[0]; W[2, 3] -= 2 * h; Lm = loss_grad(p, G[tr], dG[tr], E[tr], F[tr])[0]; W[2, 3] += h
print(f"gradient check dL/dW[2,3]: analytic {g[1][2, 3]:.8f}  numerical {(Lp - Lm) / (2 * h):.8f}")

# 2. Adam
m = [np.zeros_like(x) for x in p]; v = [np.zeros_like(x) for x in p]; steps = 1000
for it in range(1, steps + 1):
    L, g = loss_grad(p, G[tr], dG[tr], E[tr], F[tr]); g[1] = g[1] + 1e-3 * p[1]; lr = 0.03 * 0.5 * (1 + np.cos(np.pi * it / steps)) + 1e-4
    for k in range(4):
        m[k] = 0.9 * m[k] + 0.1 * g[k]; v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
        p[k] -= lr * m[k] / (1 - 0.9 ** it) / (np.sqrt(v[k] / (1 - 0.999 ** it)) + 1e-8)
    if it in (1, 100, 300, 1000):
        en, fo, _ = forward(p, G[te], dG[te])
        print(f"step {it:5d}  loss {L:9.5f}  test RMSE: {1000 * rmse(en / n, E[te] / n):7.1f} meV/atom {1000 * rmse(fo, F[te]):7.1f} meV/A")
print(f"spread of the test forces: {1000 * F[te].std():.0f} meV/A")

# 3. energy-volume curve
aa = np.linspace(5.25, 5.62, 9)
nn = []
for a in aa:
    g0, d0 = desc(diamond(a)); nn.append(forward(p, ((g0 - mu) / sd)[None], (d0 / sd[None, :, None, None])[None])[0][0] / 8)
ref = [pot.energy(diamond(a)) / 8 for a in aa]
fit = lambda e: -np.polyfit(aa, e, 2)[1] / (2 * np.polyfit(aa, e, 2)[0])
print(f"lattice constant: network {fit(nn):.3f} A, reference {fit(ref):.3f} A; cohesive energy {min(nn):.3f} vs {min(ref):.3f} eV/atom")
```

**Data.** All structures have eight atoms, so `G` and `dG` are plain arrays and the whole training set is one tensor contraction. `dG[s, i, k, l, a]` is the derivative of feature $k$ of atom $i$ with respect to coordinate $a$ of atom $l$.

**Forward.** `t1 = 1 - t*t` is $\phi'$ for tanh. `D` is $\partial\varepsilon_i/\partial G_{ik}$, and forces are its contraction with `-dG`.

**Backward.** `Q` and `q` are $Q_{ik}$ and $s_{ih}$ of section 4.3. The array `r` collects the terms multiplying $G_{ik}$ in the $W$ gradient: the energy part $a\phi'$ and the force part $a\phi''s$. The second force term $a\phi'Q$ is added separately. The gradient check catches any sign error in seconds; do it before every new architecture.

**Regularisation.** The term `1e-3 * p[1]` is weight decay, the ridge prior of Module 03 applied to $W$.

**Results.** The test force error falls to about 0.12 eV/Å, 4 % of the force spread, and the energy error to about 4 meV/atom. Now set the number of structures to 60 (48 for training): the training loss becomes *lower*, but the test force error rises to about 0.5 eV/Å. That is overfitting, visible only because the test set is separate. The lattice constant and cohesive energy, never given as labels, agree with the reference because the training volumes surround the minimum.
:::

## Review quiz

:::quiz single
What makes a Behler–Parrinello descriptor permutation invariant?
- [x] The sum over neighbours
- [ ] The cutoff function
- [ ] The hidden layer
- [ ] Feature scaling
> A sum does not depend on the order of its terms.
:::

:::quiz single
$G^4$ differs from $G^5$ because it also contains
- [x] the distance between the two neighbours
- [ ] a dihedral angle
- [ ] the atomic mass
- [ ] the total energy
> The factor exp(−η r_jk²) f_c(r_jk) makes G⁴ narrow.
:::

:::quiz multi
Increasing ζ in an angular symmetry function
- [ ] changes the number of elements
- [x] narrows the angular peak
- [x] increases angular resolution
- [ ] increases the cutoff
> The width is about √(2/ζ) rad.
:::

:::quiz single
Precomputing $\partial G/\partial\mathbf r$ is possible because
- [ ] the cutoff is short
- [x] descriptors do not contain trainable parameters
- [ ] the network is linear
- [ ] forces are zero in training
> In message-passing networks the features change during training.
:::

:::quiz single
An "extrapolation warning" means that
- [ ] the time step is too long
- [ ] the energy is positive
- [ ] the neighbour list overflowed
- [x] a symmetry function left the range seen in training
> A simple and useful one-dimensional test of the training domain.
:::

## Challenge questions

1. **Counting.** A ternary system uses 8 radial functions per element and 16 angular functions per element pair. How many inputs per atom, and how many for six elements?

:::answer Answer
$8N+16N(N+1)/2$: for $N=3$, $24+96 = 120$; for $N = 6$, $48+336 = 384$. The number of networks (one per element) also doubles, and each needs enough data. Graph networks with learned element embeddings avoid this growth.
:::

2. **Why sum, not concatenate?** Why does the descriptor sum over neighbours rather than list them sorted by distance?

:::answer Answer
Sorting is permutation invariant but not smooth: when two neighbours exchange order, the entries swap continuously but their derivatives jump, so forces are discontinuous. A symmetric sum is smooth. The number of neighbours can also change without changing the length of the sum.
:::

**Read next.** Behler and Parrinello, *Phys. Rev. Lett.* 98, 146401 (2007). Behler, *J. Chem. Phys.* 134, 074106 (2011) and "Four generations of high-dimensional neural network potentials", *Chem. Rev.* 121, 10037 (2021). Smith, Isayev and Roitberg, *Chem. Sci.* 8, 3192 (2017).
