---
title: "Gaussian Approximation Potentials and SOAP"
part: Part II · Descriptors, Kernels and Linear Models
focus: ★★★ Essential
time: 7 h
summary: Kernel potentials derived from the start. Gaussian-process regression, learning from sums and derivatives, sparse approximation; the smooth overlap of atomic positions, with the rotational average carried out analytically to give the power spectrum. A working Gaussian-process potential trained on forces, with uncertainties.
---

The Gaussian approximation potential (GAP; Bartók, Payne, Kondor and Csányi, 2010) replaces the network by a Gaussian process: the energy of a new environment is a weighted sum of similarities to known environments. It needs little data, has few hyperparameters, and predicts its own uncertainty.

## 5.1 Gaussian-process regression

**Assumption**: any set of function values is jointly Gaussian with zero mean and covariance $\langle\varepsilon(x)\varepsilon(x')\rangle = k(x,x')$. With noisy observations $\mathbf y = \boldsymbol\varepsilon+\text{noise}$, the joint distribution of data and a new value is

$$\begin{pmatrix}\mathbf y\\\varepsilon_*\end{pmatrix}\sim\mathcal N\left(0,\begin{pmatrix}K+\sigma^2I & \mathbf k_*\\\mathbf k_*^T & k_{**}\end{pmatrix}\right).$$

**Conditioning.** Let $z = \varepsilon_*-\mathbf w^T\mathbf y$ and choose $\mathbf w$ so that $z$ is uncorrelated with $\mathbf y$: $\langle z\mathbf y^T\rangle = \mathbf k_*^T-\mathbf w^T(K+\sigma^2I) = 0$, so $\mathbf w = (K+\sigma^2I)^{-1}\mathbf k_*$. For Gaussian variables uncorrelated means independent, so given $\mathbf y$ the value $\varepsilon_* = z+\mathbf w^T\mathbf y$ has mean $\mathbf w^T\mathbf y$ and variance $\langle z^2\rangle$:

$$\boxed{\;\bar\varepsilon_* = \mathbf k_*^T(K+\sigma^2I)^{-1}\mathbf y,\qquad\mathrm{var}_* = k_{**}-\mathbf k_*^T(K+\sigma^2I)^{-1}\mathbf k_*\;}$$

The mean has the form $\sum_s\alpha_sk(x_*,x_s)$. The variance does not depend on the labels: it says how far $x_*$ is from the data.

:::widget gp
:::

**Hyperparameters** (length scale, amplitude, noise) maximise the marginal likelihood $\ln p(\mathbf y) = -\frac12\mathbf y^T(K+\sigma^2I)^{-1}\mathbf y-\frac12\ln\det(K+\sigma^2I)-\frac n2\ln2\pi$: the first term rewards fit, the second penalises flexibility.

:::quiz single
Far from all training data, a GP with a zero-mean prior and a decaying kernel predicts
- [ ] the last training value, with small variance
- [x] zero (the prior mean), with the full prior variance
- [ ] infinity
- [ ] the average of the training data, with zero variance
> All covariances k(x*, x_s) vanish, so nothing is learned about x*. This is the "I don't know" signal used in active learning.
:::

## 5.2 Learning from total energies and forces

DFT gives sums and derivatives, not atomic energies. Both are **linear** operations on $\varepsilon$, and linear operations on a Gaussian process are Gaussian:

$$\langle E_AE_B\rangle = \sum_{i\in A}\sum_{j\in B}k(x_i,x_j),$$

$$\Big\langle\frac{\partial E_A}{\partial r_{l\alpha}}E_B\Big\rangle = \sum_{ij}\frac{\partial k(x_i,x_j)}{\partial r_{l\alpha}},\qquad\Big\langle\frac{\partial E_A}{\partial r_{l\alpha}}\frac{\partial E_B}{\partial r_{m\beta}}\Big\rangle = \sum_{ij}\frac{\partial^2k(x_i,x_j)}{\partial r_{l\alpha}\,\partial r_{m\beta}} .$$

So one builds a covariance matrix between *labels* of any kind and uses the same boxed formulas. In a compact notation: collect the unknown atomic energies in $\boldsymbol\varepsilon$, write labels as $\mathbf y = L^T\boldsymbol\varepsilon$ with a linear operator $L$ (sums and derivatives), then $\langle\mathbf y\mathbf y^T\rangle = L^TKL$.

### Sparse GAP

With $n$ labels the exact GP costs $O(n^3)$. GAP chooses $M\ll n$ representative environments (by CUR or farthest-point sampling) and assumes that $\varepsilon(x) = \sum_{m}\alpha_mk(x,x_m)$. With $K_{MM}$ among representatives and $K_{nM}$ between labels and representatives, minimise

$$\mathcal L = (\mathbf y-K_{nM}\boldsymbol\alpha)^T\Sigma^{-1}(\mathbf y-K_{nM}\boldsymbol\alpha)+\boldsymbol\alpha^TK_{MM}\boldsymbol\alpha .$$

The second term is the squared norm of the function in the space defined by the kernel, $\|\varepsilon\|^2 = \sum\alpha_m\alpha_{m'}k(x_m,x_{m'})$. Setting $\partial\mathcal L/\partial\boldsymbol\alpha = 0$:

$$\boxed{\;\boldsymbol\alpha = \big[K_{MM}+K_{Mn}\Sigma^{-1}K_{nM}\big]^{-1}K_{Mn}\Sigma^{-1}\mathbf y\;}$$

Training costs $O(nM^2)$, and prediction $O(M)$ kernels per atom: GAP is slower than linear or neural models because $M$ is typically several thousand. $\Sigma$ holds a separate noise for each label: small for crystals, larger for liquids. This per-configuration weighting is one reason for GAP's quality.

## 5.3 SOAP: averaging over rotations exactly

A kernel needs a similarity between environments. Represent the neighbours by a smooth density

$$\rho_i(\mathbf r) = \sum_je^{-|\mathbf r-\mathbf r_{ij}|^2/2\sigma^2}f_c(r_{ij}).$$

The overlap $S(\rho,\rho') = \int\rho(\mathbf r)\rho'(\mathbf r)d\mathbf r$ is permutation invariant but changes when one environment is rotated. Average over all rotations:

$$k(\rho,\rho') = \int d\hat R\left|\int\rho(\mathbf r)\rho'(\hat R\mathbf r)d\mathbf r\right|^\nu .$$

For $\nu = 1$ the average can be taken inside, smearing each density into spherical shells, and all angular information is lost. The smallest useful value is $\nu = 2$.

**Step 1. Expand** in orthonormal radial functions and spherical harmonics: $\rho(\mathbf r) = \sum_{nlm}c_{nlm}g_n(r)Y_{lm}(\hat{\mathbf r})$.

**Step 2. Rotate.** A rotation mixes only $m$: $c_{nlm}\to\sum_{m'}D^l_{mm'}(\hat R)c_{nlm'}$. The overlap becomes

$$S(\hat R) = \sum_{lmm'}D^l_{mm'}(\hat R)\,I^l_{mm'},\qquad I^l_{mm'} = \sum_nc^*_{nlm}\,c'_{nlm'} .$$

**Step 3. Integrate** $|S|^2$ using the orthogonality of the Wigner matrices, $\int d\hat R\,D^{l*}_{mm'}D^{\lambda}_{\mu\mu'} = \frac{8\pi^2}{2l+1}\delta_{l\lambda}\delta_{m\mu}\delta_{m'\mu'}$:

$$k = \sum_l\frac{8\pi^2}{2l+1}\sum_{mm'}|I^l_{mm'}|^2 = \sum_{nn'l}\frac{8\pi^2}{2l+1}\Big(\sum_mc^*_{nlm}c_{n'lm}\Big)^{*}\Big(\sum_{m'}c'^{*}_{nlm'}c'_{n'lm'}\Big).$$

**Step 4. Read off the descriptor.** The kernel is a dot product, $k = \mathbf p\cdot\mathbf p'$, of the **power spectrum**

$$\boxed{\;p_{nn'l} = \pi\sqrt{\frac{8}{2l+1}}\sum_mc^*_{nlm}\,c_{n'lm}\;}$$

The final kernel is normalised and raised to a power: $K = \big(\mathbf p\cdot\mathbf p'/|\mathbf p||\mathbf p'|\big)^\zeta$ with $\zeta = 2$–4. The dot product alone is a three-body model; $\zeta>1$ adds products of invariants and higher body order.

**The power spectrum is a three-body function.** For sharp densities ($\sigma\to0$), $c_{nlm} = \sum_jg_n(r_{ij})Y^*_{lm}(\hat{\mathbf r}_{ij})$. Insert this and use the addition theorem $\sum_mY_{lm}(\hat{\mathbf a})Y^*_{lm}(\hat{\mathbf b}) = \frac{2l+1}{4\pi}P_l(\hat{\mathbf a}\cdot\hat{\mathbf b})$:

$$\sum_mc^*_{nlm}c_{n'lm} = \frac{2l+1}{4\pi}\sum_{jk}g_n(r_{ij})\,g_{n'}(r_{ik})\,P_l(\cos\theta_{jik}).$$

SOAP, symmetry functions and Stillinger–Weber therefore contain the same information, distances and one angle, in different bases.

```python
import numpy as np
from mlip import rattle, diamond, neighbors, bessel, real_sph_harm, legendre, triplets, random_rotation, scatter

s = rattle(diamond(), 0.1, 3); rc, nm, lm = 5.0, 4, 3
def power_from_density(s):
    i, j, D, d = neighbors(s, rc)
    g, Y = bessel(d, nm, rc), real_sph_harm(D, lm)
    c = scatter(i, g[:, :, None] * Y[:, None, :], len(s))              # c[atom, n, (l, m)]: one sum over neighbours
    return np.stack([4 * np.pi / (2 * l + 1) * np.einsum("anm,akm->ank", c[:, :, l*l:(l+1)**2], c[:, :, l*l:(l+1)**2]) for l in range(lm + 1)], -1)
P1 = power_from_density(s)
i, j, D, d = neighbors(s, rc); g = bessel(d, nm, rc); u = D / d[:, None]
p, q = triplets(i, len(s)); PL = legendre((u[p] * u[q]).sum(1), lm)[0]
P2 = scatter(i[p], g[p][:, :, None, None] * g[q][:, None, :, None] * PL[:, None, None, :], len(s))
P2 += scatter(i, g[:, :, None, None] * g[:, None, :, None] * np.ones(lm + 1), len(s))          # the j = k terms
print("density route equals the sum over triplets:", np.abs(P1 - P2).max())
R = random_rotation(5); t = s.copy(pos=s.pos @ R.T, cell=s.cell @ R.T)
print("change under a random rotation            :", np.abs(power_from_density(t) - P1).max())
print("number of pairs:", len(i), " number of triplets:", len(p))
```

:::quiz multi
Which statements about the SOAP power spectrum are correct?
- [x] It is invariant under rotations because the m index is contracted
- [x] It can be computed with one sum over neighbours, without an explicit loop over triplets
- [ ] It distinguishes every pair of different environments
- [x] It is equivalent to a sum over pairs of neighbours with Legendre polynomials of the angle
> There are pairs of distinct environments with identical power spectra (Module 08). In practice neighbouring atoms usually break the ambiguity.
:::

## 5.4 A Gaussian-process potential trained on forces

:::exercise GP with derivative observations
In one dimension with $k(x,x') = e^{-(x-x')^2/2\ell^2}$, write `gp_from_derivatives(X, dy, Xs, ell, sn)` that receives only derivatives $dy_s = \varepsilon'(x_s)$ and returns the posterior mean of $\varepsilon$ at `Xs`. You need $\langle\varepsilon'(x)\varepsilon'(x')\rangle = \partial_x\partial_{x'}k$ and $\langle\varepsilon(x_*)\varepsilon'(x)\rangle = \partial_xk(x_*,x)$.

```python starter
import numpy as np

def gp_from_derivatives(X, dy, Xs, ell, sn=1e-4):
    return np.zeros(len(Xs))
```

```python solution
import numpy as np

def gp_from_derivatives(X, dy, Xs, ell, sn=1e-4):
    r = X[:, None] - X[None, :]
    k = np.exp(-r ** 2 / (2 * ell ** 2))
    Kdd = k * (1 / ell ** 2 - r ** 2 / ell ** 4)
    rs = Xs[:, None] - X[None, :]
    Ksd = np.exp(-rs ** 2 / (2 * ell ** 2)) * rs / ell ** 2
    return Ksd @ np.linalg.solve(Kdd + sn ** 2 * np.eye(len(X)), dy)
```

```python tests
import numpy as np
v = lambda r: (1 - np.exp(-1.5 * (r - 1.4))) ** 2
dv = lambda r: 2 * 1.5 * np.exp(-1.5 * (r - 1.4)) * (1 - np.exp(-1.5 * (r - 1.4)))
X = np.linspace(1.0, 3.0, 12); Xs = np.linspace(1.05, 2.95, 60)
m = gp_from_derivatives(X, dv(X), Xs, 0.5)
diff = m - v(Xs)
check(np.ptp(diff) < 0.02, "a Morse curve is recovered from 12 forces, up to a constant")
check(np.ptp(m) > 0.3, "the prediction is not flat")
```

**Line by line.** Differentiating $e^{-(x-x')^2/2\ell^2}$ once with respect to $x'$ gives $+(x-x')/\ell^2$ times $k$, and once more with respect to $x$ gives $(1/\ell^2-(x-x')^2/\ell^4)k$. The integration constant is invisible to forces, so the test compares shapes.
:::

The next block trains a sparse GAP for silicon with the polynomial SOAP kernel on energies and forces, and shows how the predicted variance grows for structures unlike the training set.

```python
import numpy as np
from mlip import diamond, rattle, StillingerWeber, power_spectrum, rmse

pot = StillingerWeber(); rng = np.random.default_rng(0); zeta = 3
desc = lambda s, grad=True: power_spectrum(s, 4.2, 4, 4, grad=grad)
make = lambda k, amp=0.12: rattle(diamond(5.431 * (1 + 0.03 * np.sin(k))), amp, seed=k)
train = [make(k) for k in range(25)]; test = [make(500 + k) for k in range(15)]
D = [desc(s) for s in train]; X = np.vstack([g for g, _ in D]); sc = X.std(0); X = X / sc
unit = lambda P: P / np.linalg.norm(P, axis=1, keepdims=True)
# farthest-point sampling of M representative environments
U = unit(X); idx = [0]; dist = np.full(len(U), 9.0)
for _ in range(99):
    dist = np.minimum(dist, 1 - U @ U[idx[-1]]); idx.append(int(np.argmax(dist)))
UM = U[idx]; KMM = (UM @ UM.T) ** zeta

def rows(g, dg):
    """Kernel rows for the total energy and for all forces of one structure."""
    P = g / sc; nrm = np.linalg.norm(P, axis=1, keepdims=True); u = P / nrm; c = u @ UM.T
    kE = (c ** zeta).sum(0)
    dkdP = zeta * c[:, :, None] ** (zeta - 1) * (UM[None] - c[:, :, None] * u[:, None, :]) / nrm[:, :, None]   # d k / d P
    kF = -np.einsum("iMk,ikla->laM", dkdP / sc, dg)
    return kE, kF.reshape(-1, len(UM))
sE, sF = 0.002 * 8, 0.03; e0 = np.mean([pot.energy(s) for s in train]) / 8
A, y = [], []
for s, (g, dg) in zip(train, D):
    kE, kF = rows(g, dg); E, F, _ = pot.compute(s)
    A += [kE[None] / sE, kF / sF]; y += [[(E - 8 * e0) / sE], F.ravel() / sF]
A, y = np.vstack(A), np.concatenate(y); s0 = 1.0
C = KMM / s0 ** 2 + A.T @ A + 1e-8 * np.eye(len(UM)); alpha = np.linalg.solve(C, A.T @ y)
res = [rows(*desc(s)) for s in test]; ref = [pot.compute(s) for s in test]
print(f"GAP with {len(UM)} representatives, {len(train)} structures: test RMSE "
      f"{1000 * rmse([(kE @ alpha) / 8 + e0 for kE, _ in res], [r[0] / 8 for r in ref]):.2f} meV/atom, "
      f"{1000 * rmse(np.concatenate([kF @ alpha for _, kF in res]), np.concatenate([r[1].ravel() for r in ref])):.0f} meV/A")
Ci = np.linalg.inv(C); KMi = np.linalg.pinv(KMM, 1e-10)
for amp in (0.05, 0.12, 0.25, 0.4):
    s = make(900, amp); u = unit(desc(s, False)[0] / sc); k = (u @ UM.T) ** zeta
    var = s0 ** 2 * (1 - np.einsum("im,mn,in->i", k, KMi, k)) + np.einsum("im,mn,in->i", k, Ci, k)
    print(f"displacement {amp:.2f} A: largest predicted std {1000 * np.sqrt(np.clip(var, 0, None)).max():6.1f} meV/atom")
```

The uncertainty rises steadily as displacements leave the training range (0.12 Å), before any DFT check is made.

## Applicability in 2D and 3D

- **3D**: GAP set quality standards for Si (Bartók et al., 2018), C (Deringer and Csányi, 2017), P, and tungsten, including liquids, surfaces and defects. It works best for one to three elements, since the length of $\mathbf p$ grows as $N_{el}^2$.
- **2D**: a graphene GAP (Rowe et al., 2018) reproduced DFT phonons including the ZA branch. The recipe: small noise for near-equilibrium structures and explicit long-range dispersion for multilayers. Phosphorus GAPs treat bulk, layered and exfoliated forms with an added $r^{-6}$ baseline.
- **Speed**: about 1–10 ms per atom per step per core, 10–100 times slower than ACE. TurboGAP and soap_turbo compress the descriptor.

:::quiz single
A GAP is trained with a constant force noise of 0.1 eV/Å for all structures, including nearly perfect graphene. What is the likely consequence?
- [ ] The potential becomes non-conservative
- [x] Phonon frequencies are poor, because small restoring forces near equilibrium are treated as noise
- [ ] The kernel matrix is no longer symmetric
- [ ] The uncertainty becomes negative
> The noise tells the GP how closely to follow each label. Near-equilibrium forces are much smaller than 0.1 eV/Å, so the model is allowed to ignore them. Use a small σ for crystalline configurations.
:::

## Review quiz

:::quiz single
In GAP, hyperparameters $\sigma_E,\sigma_F$ play the role of
- [x] expected errors (noise) of the labels
- [ ] the width of atomic densities
- [ ] the smearing of DFT
- [ ] learning rates
> They can be set per configuration type.
:::

:::quiz single
The number of representative environments M affects
- [ ] only the training time
- [x] the cost of each prediction, which grows linearly with M
- [ ] nothing
- [ ] only the memory of DFT
> Each atom needs M kernel evaluations.
:::

:::quiz multi
The covariance between a force and an energy label is
- [ ] the second derivative of the kernel
- [ ] zero by symmetry
- [x] needed to train on both kinds of data consistently
- [x] a first derivative of the kernel, summed over atoms
> Force–force covariances contain the second derivatives.
:::

:::quiz single
Raising the normalised SOAP kernel to the power ζ = 4
- [ ] breaks rotation invariance
- [x] makes the kernel more selective and adds higher body order
- [ ] removes the need for a cutoff
- [ ] makes the model two-body
> Similarities below one shrink quickly under powers.
:::

:::quiz single
The predictive variance of a GP depends on
- [ ] the DFT code
- [x] the positions of the training inputs, not on their labels
- [ ] the labels only
- [ ] the mean prediction
> var = k** − k*ᵀ(K+σ²)⁻¹k*.
:::

## Challenge questions

1. **Why ν = 1 fails.** Show that with $\nu = 1$ the rotationally averaged overlap depends only on radial information.

:::answer Answer
$\int d\hat R\,S(\hat R) = \sum_{lmm'}I^l_{mm'}\int d\hat R\,D^l_{mm'}(\hat R)$. By orthogonality with $D^0 = 1$, only $l = 0$ survives, giving $8\pi^2\sum_nc^*_{n00}c'_{n00}$. The coefficients $c_{n00}\propto\sum_jg_n(r_{ij})$ contain distances only.
:::

2. **Kernel or features?** The $\zeta = 1$ SOAP kernel is a linear model in $\mathbf p$. When is it better to solve for $M$ kernel weights and when for the coefficients of $\mathbf p$?

:::answer Answer
Both give the same function (for equivalent regularisation). Solving for coefficients costs $O(nK^2)$ with $K$ the descriptor length and gives a prediction cost independent of $M$; so for $K<M$ the linear form is better. This observation leads to SNAP and linear ACE. For $\zeta>1$ the equivalent feature space has dimension of order $K^\zeta$, and the kernel form is the only practical one.
:::

**Read next.** Bartók et al., *Phys. Rev. Lett.* 104, 136403 (2010). Bartók, Kondor and Csányi, *Phys. Rev. B* 87, 184115 (2013). Deringer et al., "Gaussian process regression for materials and molecules", *Chem. Rev.* 121, 10073 (2021). Rowe et al., *Phys. Rev. B* 97, 054303 (2018).
