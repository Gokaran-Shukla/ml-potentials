---
title: "Deep Potential and Neuroevolution Potentials"
part: Part II · Descriptors, Kernels and Linear Models
focus: ★★★ Essential
time: 7 h
summary: Two families built for very large simulations. The smooth Deep Potential descriptor derived and proved invariant and permutation symmetric, its relation to ACE, compression; NEP descriptors, the evolution strategy that trains them derived from the likelihood-ratio trick, and complete input files for DeePMD-kit and GPUMD.
---

DeePMD-kit scales to billions of atoms on supercomputers. NEP, in the GPUMD package, brings near-empirical-potential speed to one desktop GPU and has become the standard tool for the thermal conductivity of 2D materials.

## 9.1 The smooth Deep Potential (DeepPot-SE)

### The local environment matrix

For each neighbour define a smooth weight

$$s(r) = \begin{cases}1/r & r<r_{cs}\\[2pt]\frac1r\,\big[x^3(-6x^2+15x-10)+1\big],\ x = \frac{r-r_{cs}}{r_c-r_{cs}} & r_{cs}\le r<r_c\\ 0 & r\ge r_c\end{cases}$$

and the generalised coordinates, one row per neighbour $j$ of atom $i$:

$$\tilde{\mathcal R}^i_j = \Big(s(r_{ij}),\ s(r_{ij})\frac{x_{ij}}{r_{ij}},\ s(r_{ij})\frac{y_{ij}}{r_{ij}},\ s(r_{ij})\frac{z_{ij}}{r_{ij}}\Big)\in\mathbb R^{N_i\times4}.$$

A small **embedding network** maps the scalar $s(r_{ij})$ to $M_1$ outputs, giving a matrix $\mathcal G^i\in\mathbb R^{N_i\times M_1}$. Let $\mathcal G^i_<$ be its first $M_2$ columns. The descriptor is

$$\boxed{\;\mathcal D^i = \frac1{N_c^2}(\mathcal G^i)^T\,\tilde{\mathcal R}^i(\tilde{\mathcal R}^i)^T\,\mathcal G^i_<\ \in\mathbb R^{M_1\times M_2}\;}$$

which a **fitting network** maps to $\varepsilon_i$.

### Proof of the symmetries

*Rotation.* $Q$ acts on the last three columns: $\tilde{\mathcal R}\to\tilde{\mathcal R}\begin{pmatrix}1&0\\0&Q^T\end{pmatrix}$. In $\tilde{\mathcal R}\tilde{\mathcal R}^T$ the matrix meets its transpose and disappears. $\mathcal G$ depends only on distances.

*Permutation.* A reordering $\Pi$ of neighbours gives $\mathcal G\to\Pi\mathcal G$, $\tilde{\mathcal R}\to\Pi\tilde{\mathcal R}$, so $\mathcal G^T\tilde{\mathcal R}\to\mathcal G^T\Pi^T\Pi\tilde{\mathcal R} = \mathcal G^T\tilde{\mathcal R}$.

*Smoothness.* Every term carries a factor $s(r)$, whose first two derivatives vanish at $r_c$.

### What it contains

Write the $4\times M_1$ matrix $T = \tilde{\mathcal R}^T\mathcal G$ explicitly: $T_{0a} = \sum_jg_a(r_j)s(r_j)$ and $T_{\alpha a} = \sum_jg_a(r_j)s(r_j)\hat r_j^\alpha$. These are ACE atomic bases with $l = 0$ and $l = 1$ and **learned radial functions**. Then

$$\mathcal D_{ab} = \frac1{N_c^2}\sum_{jk}g_ag_b\,s_js_k\,(1+\cos\theta_{jik}):$$

a three-body descriptor with only $l = 0,1$. High angular resolution must come from the fitting network, which forms products of many $\mathcal D_{ab}$. This explains both the speed and the need for many data. The three-body embedding `se_e3` and the attention models DPA-1 and DPA-2 improve on this.

:::exercise The Deep Potential descriptor
Write `dp_descriptor(D, G, M2)` for the neighbour vectors `D` (n, 3), with $s = 1/r$, a function `G(s)` returning an `(n, M1)` array, and no normalisation.

```python starter
import numpy as np

def dp_descriptor(D, G, M2):
    M1 = G(np.ones(1)).shape[1]
    return np.zeros((M1, M2))
```

```python solution
import numpy as np

def dp_descriptor(D, G, M2):
    r = np.linalg.norm(D, axis=1)
    s = 1 / r
    R = np.column_stack([s, s[:, None] * D / r[:, None]])
    g = G(s)
    T = g.T @ R
    return T @ T[:M2].T
```

```python tests
import numpy as np
from mlip import random_rotation
rng = np.random.default_rng(0); W, b = rng.standard_normal((1, 6)), rng.standard_normal(6)
G = lambda s: np.tanh(s[:, None] @ W + b)
D = rng.uniform(-3, 3, (10, 3)); d = dp_descriptor(D, G, 3)
check(d.shape == (6, 3) and np.abs(d).max() > 1e-3, "shape (M1, M2) and nonzero")
check_close(dp_descriptor(D @ random_rotation(2).T, G, 3), d, "rotation invariant", tol=1e-10)
check_close(dp_descriptor(D[::-1], G, 3), d, "permutation invariant", tol=1e-10)
r = np.linalg.norm(D, axis=1); u = D / r[:, None]; g = G(1 / r) / r[:, None]
check_close(d, np.einsum("ja,kb,jk->ab", g, g[:, :3], 1 + u @ u.T), "equals the double sum with 1 + cos(theta)", tol=1e-10)
```

**Line by line.** `T = g.T @ R` contracts the neighbour index first. This order costs $O(n)$; forming $\tilde{\mathcal R}\tilde{\mathcal R}^T$ first would cost $O(n^2)$. `T[:M2]` selects the first $M_2$ embedding outputs.
:::

### Compression

After training, the embedding network is a set of $M_1$ one-dimensional functions of $s$. **Model compression** tabulates them as fifth-order polynomials on a grid, avoiding the network evaluation for every neighbour: a speed-up of about 10 with no loss of accuracy.

```json
{
  "model": {
    "type_map": ["Mo", "S"],
    "descriptor": {"type": "se_e2_a", "rcut": 7.0, "rcut_smth": 1.0, "sel": [60, 120],
                   "neuron": [25, 50, 100], "axis_neuron": 16, "activation_function": "tanh", "seed": 1},
    "fitting_net": {"neuron": [240, 240, 240], "resnet_dt": true, "seed": 1}
  },
  "learning_rate": {"type": "exp", "start_lr": 1e-3, "stop_lr": 3.5e-8, "decay_steps": 5000},
  "loss": {"type": "ener", "start_pref_e": 0.02, "limit_pref_e": 1, "start_pref_f": 1000, "limit_pref_f": 1,
           "start_pref_v": 0.01, "limit_pref_v": 1},
  "training": {"training_data": {"systems": ["data/train"], "batch_size": "auto"},
               "validation_data": {"systems": ["data/valid"], "batch_size": 1},
               "numb_steps": 1000000, "disp_file": "lcurve.out", "save_freq": 10000}
}
```

```bash
python -c "import dpdata; d = dpdata.LabeledSystem('OUTCAR', fmt='vasp/outcar'); d.to('deepmd/npy', 'data/train', set_size=200)"
dp train input.json && dp freeze -o graph.pb && dp compress -i graph.pb -o graph-compress.pb
dp test -m graph-compress.pb -s data/valid -n 200
```

The prefactors change during training in proportion to the learning rate, $p(t) = p_{limit}+(p_{start}-p_{limit})\,\eta(t)/\eta(0)$: forces first, energies last.

**The DPA family.** DPA-1 adds attention over neighbours and element-type embeddings; DPA-2 adds message passing and multitask pre-training (OpenLAM); DPA-3 passes messages on a series of line graphs (atoms, bonds, angles); DPA-4 uses SO(2) convolutions in edge-aligned frames (Module 14).

:::quiz single
Which angular channels does the se_e2_a descriptor contain before the fitting network?
- [ ] All l up to 8
- [x] l = 0 and l = 1 only
- [ ] l = 2 only
- [ ] None: it is purely radial
> The generalised coordinates (1, x/r, y/r, z/r) are the l = 0 and l = 1 harmonics. Products in the fitting network generate higher angular dependence.
:::

## 9.2 Neuroevolution potentials (NEP)

**Descriptor** (Fan et al., 2021, 2022). Radial functions are combinations of Chebyshev polynomials, with trainable coefficients $c^{IJ}_{nk}$ for each pair of species:

$$f_n(r) = \sum_kc^{IJ}_{nk}\Big[T_k\Big(\frac{2r}{r_c}-1\Big)+1\Big]\frac{f_c(r)}2 .$$

Radial descriptors: $q_n^i = \sum_jf_n(r_{ij})$. Angular descriptors: three-body

$$q^i_{nl} = \sum_{jk}g_n(r_{ij})g_n(r_{ik})P_l(\cos\theta_{jik}) = \frac{4\pi}{2l+1}\sum_m|A^i_{nlm}|^2$$

by the addition theorem (the density trick), plus selected four- and five-body invariants of $A_{nlm}$, with a separate, shorter angular cutoff. Only the *diagonal* $n = n'$ is used, which keeps the descriptor short. A network with a **single hidden layer** (30–100 neurons) maps it to $\varepsilon_i$. A NEP model has only $10^3$–$10^4$ parameters.

### Training without backpropagation

NEP is trained by a natural evolution strategy (SNES). Draw parameters $\mathbf z\sim\pi(\mathbf z|\theta)$ and minimise the *expected* loss $J(\theta) = \int L(\mathbf z)\pi(\mathbf z|\theta)d\mathbf z$.

**The likelihood-ratio trick.** Since $\nabla_\theta\pi = \pi\nabla_\theta\ln\pi$,

$$\nabla_\theta J = \int L(\mathbf z)\,\nabla_\theta\ln\pi(\mathbf z|\theta)\,\pi\,d\mathbf z\approx\frac1\lambda\sum_{k=1}^\lambda L(\mathbf z_k)\nabla_\theta\ln\pi(\mathbf z_k|\theta):$$

only *values* of the loss are needed, no gradient of the force error, so no second derivatives of the network.

For a separable Gaussian $\mathbf z = \mathbf m+\boldsymbol\sigma\circ\mathbf s$, $\mathbf s\sim\mathcal N(0,I)$: $\nabla_{m}\ln\pi = \mathbf s/\sigma$ and $\nabla_\sigma\ln\pi = (\mathbf s^2-1)/\sigma$. The **natural gradient** multiplies by the inverse Fisher matrix, which is $\sigma^2$ for $m$ and $\sigma^2/2$ for $\sigma$. (Check: $\langle(\partial_m\ln\pi)^2\rangle = 1/\sigma^2$, $\langle(\partial_\sigma\ln\pi)^2\rangle = \langle(s^2-1)^2\rangle/\sigma^2 = 2/\sigma^2$.) The updates become

$$\boxed{\;\mathbf m\leftarrow\mathbf m+\eta_m\,\boldsymbol\sigma\circ\sum_ku_k\mathbf s_k,\qquad\boldsymbol\sigma\leftarrow\boldsymbol\sigma\circ\exp\Big(\frac{\eta_\sigma}2\sum_ku_k(\mathbf s_k^2-1)\Big)\;}$$

where the losses are replaced by **rank-based utilities** $u_k$ (best sample largest), which makes the method insensitive to the scale of the loss. The exponential keeps $\sigma>0$.

```python
import numpy as np
from mlip import StillingerWeber, diamond, rattle, power_spectrum, rmse

pot = StillingerWeber(); rng = np.random.default_rng(0)
make = lambda k: rattle(diamond(5.431 * (1 + 0.04 * np.sin(k))), 0.12, seed=k)
S = [make(k) for k in range(100)]
def desc(s):                                                         # NEP-like: radial terms and the diagonal n = n'
    G, dG = power_spectrum(s, 4.2, 6, 3, n3=4); keep, c = list(range(6)), 6
    for a in range(4):
        for b in range(a, 4):
            keep += list(range(c, c + 4)) if a == b else []; c += 4
    return G[:, keep], dG[:, keep]
G, dG = map(np.array, zip(*[desc(s) for s in S])); E = np.array([pot.energy(s) / 8 for s in S]); F = np.array([pot.compute(s)[1] for s in S])
mu, sd = G[:80].mean((0, 1)), G[:80].std((0, 1)); G = (G - mu) / sd; dG = dG / sd[:, None, None]; e0, es, fs = E[:80].mean(), E[:80].std(), F.std()
H, K = 10, G.shape[2]; nP = H * (K + 2) + 1
J = np.moveaxis(dG, 2, 3).reshape(100, 8, 8, K, 3)                    # (structure, i, l, k, xyz)
def predict(z, sl):
    a, b, W, c = z[:H], z[H:2 * H], z[2 * H:-1].reshape(H, K) / np.sqrt(K), z[-1]
    t = np.tanh(G[sl] @ W.T + b); D = (a * (1 - t * t)) @ W
    return e0 + es * ((t @ a).mean(1) + c), -es * np.einsum("sik,silkx->slx", D, J[sl])
def loss(z, sl):
    e, f = predict(z, sl); return ((e - E[sl]) ** 2).mean() / es ** 2 + ((f - F[sl]) ** 2).mean() / fs ** 2

lam = 4 + int(3 * np.log(nP)) * 2; m, sig = rng.uniform(-0.5, 0.5, nP), np.full(nP, 0.1)
u = np.maximum(0, np.log(lam / 2 + 1) - np.log(np.arange(1, lam + 1))); u = u / u.sum() - 1 / lam      # utilities, best first
eta = (3 + np.log(nP)) / (5 * np.sqrt(nP)); tr, te = slice(0, 80), slice(80, 100)
for gen in range(1, 801):
    s = rng.standard_normal((lam, nP)); L = np.array([loss(m + sig * x, tr) for x in s]); s = s[np.argsort(L)]
    m = m + sig * (u @ s); sig = sig * np.exp(eta / 2 * (u @ (s * s - 1)))
    if gen in (1, 100, 300, 800):
        e, f = predict(m, te); print(f"generation {gen:5d}: loss {L.min():7.4f}   test {1000 * rmse(e, E[te]):6.1f} meV/atom, force RMSE {1000 * rmse(f, F[te]):5.0f}, median |error| {1000 * np.median(abs(f - F[te])):4.0f} meV/A")
print(f"{nP} parameters, population {lam}; force spread {1000 * F[te].std():.0f} meV/A")
```

The evolution strategy steadily lowers the loss without a single derivative of the loss. The median error is less than half of the RMSE: a few atoms with unusually short bonds, outside the training range, dominate the RMSE. Always look at both numbers. Real NEP training runs $10^5$ generations with a population of about 50 on a GPU.

### Practical input

```text
# nep.in  (GPUMD)                       # run.in: thermal conductivity with HNEMD
type        2 Mo S                      potential    nep.txt
version     4                           velocity     300
cutoff      8 5                         ensemble     npt_scr 300 300 100 0 0 0 100 100 100 1000
n_max       8 6                         time_step    1
basis_size  8 6                         run          500000
l_max       4 2 1                       ensemble     nvt_nhc 300 300 100
neuron      50                          compute_hnemd 1000 0.00002 0 0
lambda_e    1.0                         compute_shc  2 250 0 1000 400.0
lambda_f    1.0                         run          10000000
lambda_v    0.1
batch       1000
generation  100000
```

**NEP89** (Liang et al.) is a single NEP for 89 elements, trained on a compact dataset and fine-tunable for one material. **qNEP** adds dynamic charges, and a **spin-NEP** line adds magnetic moments.

:::quiz multi
What does the evolution strategy offer for training a potential?
- [x] Only the value of the loss is needed, so no second derivatives of the network
- [x] Parallelism: each member of the population is evaluated independently
- [ ] Fewer loss evaluations than gradient descent for networks with 10⁷ parameters
- [x] Insensitivity to the scale of the loss, through rank-based utilities
> The variance of the gradient estimate grows with the number of parameters. The approach is practical because NEP models have only thousands of parameters.
:::

## Applicability in 2D and 3D

| | 3D | 2D |
|---|---|---|
| DeePMD | Water, ices, alloys, ferroelectrics, battery materials, planetary interiors; huge scale | Used for TMD, In₂Se₃ and HfO₂-type films; set `rcut` 7–9 Å for layered systems |
| NEP | Metals (UNEP-v1: 16 metals and their alloys), amorphous silicon and silica, perovskites | **Outstanding for heat transport**: graphene, h-BN, MoS₂, C₆₀ networks, moiré and heterostructures with $10^4$–$10^6$ atoms |
| Limits | Many elements need many data | Interlayer meV energies need weighted data; combine with D3 (`NEP-D3`) |

:::quiz single
Why is NEP so popular for the thermal conductivity of 2D materials?
- [ ] It includes phonon–electron scattering
- [x] Converged Green–Kubo or HNEMD needs cells of >10⁴ atoms and tens of ns, which needs a potential with near-empirical cost, and GPUMD uses the correct many-body heat current
- [ ] It treats phonons quantum mechanically
- [ ] It needs no training data
> Flexural phonons have long wavelengths and lifetimes, so size and time are critical. MD is classical: below the Debye temperature quantum corrections are needed (Module 19).
:::

## Review quiz

:::quiz single
In DeepPot-SE the embedding network acts on
- [x] one scalar per neighbour, s(r)
- [ ] the total energy
- [ ] the whole coordinate matrix
- [ ] the forces
> That is why it can be tabulated in model compression.
:::

:::quiz single
NEP training needs only values of the loss because
- [ ] the loss is convex
- [ ] forces are not used
- [x] it uses the likelihood-ratio form of the gradient of an expected loss
- [ ] the network is linear
> ∇J = ⟨L ∇ln π⟩.
:::

:::quiz multi
Why is NEP fast?
- [ ] It ignores angular terms
- [x] Hand-written GPU kernels
- [x] Short descriptor (diagonal radial pairs)
- [x] One small hidden layer
> Angular terms are included with the density trick.
:::

:::quiz single
The factor $s(r)\sim1/r$ in Deep Potential
- [ ] violates smoothness
- [ ] removes the cutoff
- [x] gives more weight to near neighbours
- [ ] makes the model electrostatic
> It is switched smoothly to zero between r_cs and r_c.
:::

:::quiz single
The natural gradient of a Gaussian's mean equals the ordinary gradient times
- [x] σ²
- [ ] σ/2
- [ ] the learning rate only
- [ ] 1/σ²
> The Fisher information of the mean is 1/σ².
:::

## Challenge questions

1. **Order of contraction.** Compare the cost of $\mathcal G^T(\tilde{\mathcal R}\tilde{\mathcal R}^T)\mathcal G_<$ and $(\mathcal G^T\tilde{\mathcal R})(\tilde{\mathcal R}^T\mathcal G_<)$ for $n = 100$, $M_1 = 100$, $M_2 = 16$.

:::answer Answer
First order: $\tilde{\mathcal R}\tilde{\mathcal R}^T$ costs $4n^2 = 40\,000$, multiplication by $\mathcal G$ costs $n^2M_1 = 10^6$, then $nM_1M_2 = 160\,000$: about $1.2\times10^6$. Second: $4nM_1 = 40\,000$ and $4M_1M_2 = 6400$: about $4.6\times10^4$, 26 times less. This is the density trick.
:::

2. **Variance of the score-function gradient.** Why are utilities shifted so that $\sum_ku_k = 0$?

:::answer Answer
Adding a constant to $L$ does not change $\nabla J$ since $\int\nabla\pi = 0$, but it adds noise $\propto$ constant $\times\sum_k\mathbf s_k/\lambda$ to the estimate. Subtracting the mean (a *baseline*) removes this noise. With $\sum u_k = 0$ a flat loss produces no systematic change of $\mathbf m$.
:::

**Read next.** Zhang et al., *Phys. Rev. Lett.* 120, 143001 (2018); "End-to-end symmetry preserving…", NeurIPS 2018. Zeng et al., "DeePMD-kit v2", *J. Chem. Phys.* 159, 054801 (2023). Fan et al., *Phys. Rev. B* 104, 104309 (2021); "GPUMD", *J. Chem. Phys.* 157, 114801 (2022). Liang et al., "NEP89", *Nature Comput. Sci.* (2026), doi:10.1038/s43588-026-01009-6.
