---
title: "Kernel Force Fields: sGDML, FCHL and On-the-Fly Learning in VASP"
part: Part II · Descriptors, Kernels and Linear Models
focus: ★★ Important
time: 6 h
summary: Learning in the gradient domain and why it conserves energy, symmetrised global models for molecules, alchemical kernels, and Bayesian linear regression with evidence maximisation, the method behind VASP's machine-learned force fields, with a complete input for bulk and layered materials.
---

GAP learns atomic energies. This module covers two other kernel routes: learning the **force field directly** in a space of functions that are automatically gradients, and the **Bayesian on-the-fly** scheme inside VASP, for many solid-state groups the easiest entry to MLIPs.

## 6.1 Gradient-domain machine learning

Model the force as a vector-valued Gaussian process, $\mathbf f(\mathbf x)\in\mathbb R^{3N}$. If we choose independent kernels for each component, the predicted field is generally not a gradient and MD drifts. Instead, *derive* the kernel from an energy prior $E\sim\mathcal{GP}(0,\kappa)$. Since $\mathbf f = -\nabla E$ is linear in $E$,

$$\langle f_a(\mathbf x)f_b(\mathbf x')\rangle = \frac{\partial^2\kappa(\mathbf x,\mathbf x')}{\partial x_a\,\partial x'_b}\equiv\mathrm{Hess}(\kappa)_{ab} .$$

The predictor from $M$ training geometries is $\hat{\mathbf f}(\mathbf x) = \sum_{s=1}^M\mathrm{Hess}(\kappa)(\mathbf x,\mathbf x_s)\,\boldsymbol\alpha_s$.

**It is conservative by construction.** Each term is $\nabla_{\mathbf x}\big[\nabla_{\mathbf x'}\kappa(\mathbf x,\mathbf x')\cdot\boldsymbol\alpha_s\big]$, a gradient of a scalar, so the curl vanishes for any coefficients, trained or not. The energy follows with the same coefficients: $\hat E(\mathbf x) = -\sum_s\nabla_{\mathbf x'}\kappa(\mathbf x,\mathbf x_s)\cdot\boldsymbol\alpha_s+c$, where only one constant $c$ is unknown.

For a stationary kernel $\kappa = g(r)$, $\mathbf r = \mathbf x-\mathbf x'$:

$$\mathrm{Hess}(\kappa) = -\nabla\nabla^Tg = -\frac{g'(r)}rI-\Big(g''(r)-\frac{g'(r)}r\Big)\hat{\mathbf r}\hat{\mathbf r}^T .$$

For $g = e^{-r^2/2\ell^2}$ this is $\frac1{\ell^2}\big(I-\frac{\mathbf r\mathbf r^T}{\ell^2}\big)g$. GDML uses a Matérn kernel ($\nu = 5/2$), which is less smooth than a Gaussian and more robust with little data.

**sGDML** adds symmetry: sum the kernel over permutations $P$ found in the data (methyl rotations, equivalent atoms), $\kappa_{sym} = \sum_{P,Q}\kappa(P\mathbf x,Q\mathbf x')$. The inputs are global descriptors (all inverse distances $1/r_{ij}$), so the model has no cutoff and no atomic decomposition. It reaches coupled-cluster quality from a few hundred geometries of one molecule, but does not transfer to other sizes. **BIGDML** extends the idea to periodic crystals using the full space-group symmetry, including graphene and 2D adsorption systems, with tens to hundreds of training structures.

:::exercise A curl-free kernel force field
Write `gdml_fit(X, F, ell, lam)` and `gdml_predict(Xs, X, alpha, ell)` for a Gaussian $\kappa$ in $d$ dimensions, using the Hessian kernel above. `X` is `(M, d)`, `F` is `(M, d)`.

```python starter
import numpy as np

def hess_kernel(A, B, ell):
    """Return array (len(A), d, len(B), d)."""
    d = A.shape[1]
    return np.zeros((len(A), d, len(B), d))

def gdml_fit(X, F, ell, lam=1e-8):
    return np.zeros_like(F)

def gdml_predict(Xs, X, alpha, ell):
    return np.zeros_like(Xs)
```

```python solution
import numpy as np

def hess_kernel(A, B, ell):
    d = A.shape[1]
    r = A[:, None, :] - B[None, :, :]
    g = np.exp(-(r ** 2).sum(-1) / (2 * ell ** 2))
    H = (np.eye(d)[None, None] - r[..., :, None] * r[..., None, :] / ell ** 2) * g[..., None, None] / ell ** 2
    return H.transpose(0, 2, 1, 3)

def gdml_fit(X, F, ell, lam=1e-8):
    n = X.size
    K = hess_kernel(X, X, ell).reshape(n, n)
    return np.linalg.solve(K + lam * np.eye(n), F.ravel()).reshape(X.shape)

def gdml_predict(Xs, X, alpha, ell):
    return np.einsum("aibj,bj->ai", hess_kernel(Xs, X, ell), alpha)
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
f = lambda x: -np.stack([np.cos(x[:, 0]) * np.cos(x[:, 1]), -np.sin(x[:, 0]) * np.sin(x[:, 1]) + 0.6 * x[:, 1]], 1)   # -grad(sin x cos y + 0.3 y^2)
X = rng.uniform(-1.5, 1.5, (40, 2)); a = gdml_fit(X, f(X), 1.0)
Xs = rng.uniform(-1.2, 1.2, (30, 2))
check(np.abs(gdml_predict(Xs, X, a, 1.0) - f(Xs)).max() < 0.02, "forces interpolated from 40 points")
h = 1e-4; p = lambda x, y: gdml_predict(np.array([[x, y]]), X, np.random.default_rng(1).standard_normal(X.shape), 1.0)[0]
curl = (p(0.3 + h, 0.2)[1] - p(0.3 - h, 0.2)[1] - p(0.3, 0.2 + h)[0] + p(0.3, 0.2 - h)[0]) / (2 * h)
check(abs(curl) < 1e-6 and np.linalg.norm(p(0.3, 0.2)) > 1e-3, "zero curl even with random coefficients")
```

**Line by line.** The kernel block for a pair of points is a $d\times d$ matrix; flattening gives an $(Md)\times(Md)$ linear system. The second test uses *untrained* coefficients: conservation is a property of the kernel, not of the fit.
:::

:::quiz single
Why does a GDML model conserve energy in MD?
- [ ] It is trained with a penalty on the curl
- [x] Every column of its kernel is the gradient of a scalar function, so any prediction is a gradient
- [ ] Its training data come from NVE trajectories
- [ ] The Matérn kernel is bounded
> A penalty would only make the curl small. Here it is exactly zero for all coefficients.
:::

## 6.2 FCHL and alchemical similarity

FCHL (Faber, Christensen, Huang and von Lilienfeld, 2018) compares distributions of distances and angles, and adds the periodic table: the similarity of two elements is a Gaussian in row $P$ and group $G$, $e^{-(P-P')^2/2\sigma_P^2-(G-G')^2/2\sigma_G^2}$. Data on silicon then inform predictions on germanium. The same idea appears in modern networks as learned element embeddings.

## 6.3 Bayesian linear regression, the engine of VASP's MLFF

VASP (6.3 and later; Jinnouchi, Karsai and Kresse, 2019) expands atomic energies in kernels centred on **local reference configurations** $\mathbf X_b$: $\varepsilon_i = \sum_bw_bK(\mathbf X_i,\mathbf X_b)$. All energies, forces and stresses are linear in $\mathbf w$: $\mathbf y = \Phi\mathbf w+\text{noise}$.

**Posterior.** With noise variance $\sigma_v^2$ and prior variance $\sigma_w^2$, the same calculation as in Module 03 gives

$$p(\mathbf w|\mathbf y) = \mathcal N(\bar{\mathbf w},\Sigma),\qquad\bar{\mathbf w} = \frac1{\sigma_v^2}\Sigma\Phi^T\mathbf y,\qquad\Sigma^{-1} = \frac1{\sigma_w^2}I+\frac1{\sigma_v^2}\Phi^T\Phi .$$

**Prediction** for a new structure with feature row $\boldsymbol\phi$: mean $\boldsymbol\phi\cdot\bar{\mathbf w}$, variance $\sigma_v^2+\boldsymbol\phi^T\Sigma\boldsymbol\phi$. The second term is the **Bayesian error**, which decides whether DFT is called.

**Evidence approximation.** The hyperparameters are found from the data. The evidence is

$$\ln p(\mathbf y|\sigma_v^2,\sigma_w^2) = -\frac{|\mathbf y-\Phi\bar{\mathbf w}|^2}{2\sigma_v^2}-\frac{|\bar{\mathbf w}|^2}{2\sigma_w^2}+\frac12\ln\det\Sigma-\frac{N_y}2\ln(2\pi\sigma_v^2)-\frac{N_w}2\ln\sigma_w^2 .$$

Let $\lambda_k$ be the eigenvalues of $\Phi^T\Phi/\sigma_v^2$. Then $\ln\det\Sigma = -\sum_k\ln(\lambda_k+1/\sigma_w^2)$. Setting the derivative with respect to $1/\sigma_w^2$ to zero:

$$-\frac{|\bar{\mathbf w}|^2}2-\frac12\sum_k\frac1{\lambda_k+1/\sigma_w^2}+\frac{N_w\sigma_w^2}2 = 0\;\Rightarrow\;\boxed{\sigma_w^2 = \frac{|\bar{\mathbf w}|^2}\gamma,\quad\sigma_v^2 = \frac{|\mathbf y-\Phi\bar{\mathbf w}|^2}{N_y-\gamma},\quad\gamma = \sum_k\frac{\lambda_k}{\lambda_k+1/\sigma_w^2}}$$

$\gamma$ is the **effective number of parameters** determined by the data: each eigen-direction counts between 0 and 1. (The derivative with respect to $\sigma_v^2$ gives the second relation in the same way.) The equations are iterated to self-consistency.

```python
import numpy as np
rng = np.random.default_rng(1)
# noisy samples of a smooth function, 30 Gaussian features: far more flexible than needed
x = np.sort(rng.uniform(0, 1, 60)); f = lambda x: np.sin(6 * x) * np.exp(-x); y = f(x) + 0.05 * rng.standard_normal(60)
cen = np.linspace(-0.1, 1.1, 30); feat = lambda x: np.exp(-(x[:, None] - cen) ** 2 / (2 * 0.12 ** 2)); Phi = feat(x)
sv2, sw2 = 1.0, 1.0
for it in range(200):
    S = np.linalg.inv(np.eye(30) / sw2 + Phi.T @ Phi / sv2); w = S @ Phi.T @ y / sv2
    lam = np.linalg.eigvalsh(Phi.T @ Phi / sv2).clip(0); gam = np.sum(lam / (lam + 1 / sw2))
    sw2, sv2 = w @ w / gam, np.sum((y - Phi @ w) ** 2) / (60 - gam)
print(f"noise found from the data: {np.sqrt(sv2):.4f} (true 0.0500);  effective parameters: {gam:.1f} of 30")
xs = np.array([0.2, 0.5, 0.8, 1.3]); P = feat(xs); err = np.sqrt(np.einsum("ab,bc,ac->a", P, S, P))
for a, m, e in zip(xs, P @ w, err):
    print(f"x = {a:.1f}  prediction {m:+.3f} +- {e:.3f}   exact {f(a):+.3f}" + ("   <- outside the data (0..1)" if a > 1 else ""))
```

**A warning in the last line.** At $x = 1.3$ the prediction is wrong by 0.27 but the reported error is only 0.03. All 30 local features vanish there, so $\boldsymbol\phi^T\Sigma\boldsymbol\phi\to0$: the model is *confidently* zero. A Gaussian process with the full kernel would return the large prior variance instead. Bayesian linear regression on local reference functions measures uncertainty only within the span of its references, one reason why VASP adds new local references whenever the environment changes.

### The on-the-fly loop

1. Predict energy, forces, stress and Bayesian errors for the current MD step.
2. If the largest force error exceeds a threshold, run DFT, add the structure, choose new local reference configurations and refit.
3. Otherwise move the atoms with the predicted forces.
4. Adjust the threshold from the recent history of errors.

After a few picoseconds more than 95–99 % of steps skip DFT.

### Complete VASP workflow

```text
# INCAR, stage 1: on-the-fly training (VASP 6.3 or later; not available in VASP 5.4.4)
SYSTEM = MoS2 monolayer 5x5
ENCUT  = 500 ; PREC = Accurate ; EDIFF = 1E-6 ; LREAL = Auto
ISMEAR = 0 ; SIGMA = 0.05 ; ISYM = 0 ; LASPH = .TRUE.
IBRION = 0 ; NSW = 20000 ; POTIM = 1.5
TEBEG  = 100 ; TEEND = 600            # heat slowly: easy configurations first
MDALGO = 3 ; LANGEVIN_GAMMA = 5 5     # Langevin thermostat, one value per species
ISIF   = 2                            # 3 for bulk (then also LANGEVIN_GAMMA_L, PMASS)
ML_LMLFF = .TRUE.
ML_MODE  = train                      # continues from ML_AB if present
ML_RCUT1 = 8.0 ; ML_RCUT2 = 5.0       # radial and angular cutoffs (Angstrom)

# Stage 2 (copy ML_ABN to ML_AB):  ML_MODE = refit     -> fast, accurate final fit in ML_FFN
# Stage 3 (copy ML_FFN to ML_FF):  ML_MODE = run       -> production MD without DFT
```

Check `ML_LOGFILE`: `grep ERR ML_LOGFILE` gives the training errors and `grep BEEF ML_LOGFILE` the Bayesian error estimates.

:::warn For layers in VASP
`ISIF = 3` relaxes the vacuum. Use `ISIF = 2` with several fixed lattice constants, or a lattice constraint (`LATTICE_CONSTRAINTS = .TRUE. .TRUE. .FALSE.` in recent versions). Turn on dispersion (`IVDW`) during training; the learned model then includes it only within the cutoff. And keep every training run at the same `ENCUT` and k-point density: `ML_AB` files made with different settings must not be merged.
:::

:::quiz multi
Which of these belong to good practice in on-the-fly training?
- [x] Heat slowly, so that new configurations appear gradually
- [x] Refit at the end for the production run
- [ ] Merge databases computed with different ENCUT to get more data
- [x] Train the bulk, then the surface or defect cell, continuing from the same database
> Different settings shift energies and forces inconsistently. Consistent data from several cells and temperatures are exactly what the database is meant to collect.
:::

## Applicability in 2D and 3D

| Method | 3D | 2D |
|---|---|---|
| sGDML | Molecules only (global) | Not suitable for sheets |
| BIGDML | Crystals with high symmetry, small cells | Shown for graphene and adsorbates; limited to one cell size |
| FCHL | Molecules, some solids | Rarely used |
| VASP MLFF | Bulk phases, melting, perovskites, thermal transport | Works well for monolayers and slabs; watch vacuum and stress; long-range electrostatics missing |

:::quiz single
VASP's Bayesian error for a monolayer is small, but a bilayer run gives wrong interlayer spacing. The training set has only monolayers. How is this possible?
- [x] The error estimate detects unfamiliar environments only through the descriptor; weakly interacting layers can look similar to a monolayer within the angular cutoff
- [ ] Bayesian errors are random numbers
- [ ] The kernel is not positive definite
- [ ] VASP cannot simulate bilayers
> An uncertainty estimate is only as good as the representation. If new neighbours enter with small cutoff weights, the kernel similarity stays near 1. Always test the property you need.
:::

## Review quiz

:::quiz single
The kernel of GDML is
- [ ] a delta function
- [ ] a Coulomb matrix
- [ ] a random forest
- [x] the Hessian of a scalar kernel
> ⟨f f'⟩ = ∂∂'κ follows from f = −∇E.
:::

:::quiz single
The effective number of parameters γ in the evidence approximation counts
- [x] directions determined by the data rather than by the prior
- [ ] atoms in the cell
- [ ] hidden layers
- [ ] MD steps
> Each eigen-direction contributes λ/(λ+1/σ_w²).
:::

:::quiz multi
sGDML models
- [x] conserve energy exactly
- [x] have no cutoff
- [ ] can be transferred to larger molecules
- [x] exploit permutational symmetries found in the data
> The global descriptor fixes the number of atoms.
:::

:::quiz single
During on-the-fly learning in VASP, DFT is called when
- [ ] the temperature falls
- [ ] every tenth step
- [ ] the energy is positive
- [x] the Bayesian error of the forces exceeds a threshold
> The threshold adapts to the recent error history.
:::

:::quiz single
The final step before production in VASP's scheme is a refit because
- [ ] POTCARs change
- [x] it gives a more accurate and much faster force field than the one built on the fly
- [ ] it adds dispersion
- [ ] the cell must be rotated
> The refit solves the least-squares problem by SVD and drops the overhead of error estimation.
:::

## Challenge questions

1. **Effective parameters.** What is $\gamma$ in the limits $\sigma_w\to\infty$ and $\sigma_w\to0$?

:::answer Answer
For $\sigma_w\to\infty$ every ratio $\lambda_k/(\lambda_k+0) = 1$, so $\gamma$ equals the number of parameters (rank of $\Phi$): ordinary least squares with the unbiased noise estimate $|\mathbf y-\Phi\bar{\mathbf w}|^2/(N_y-N_w)$. For $\sigma_w\to0$ all ratios vanish, $\gamma = 0$, the weights are frozen at zero and the "noise" absorbs the entire signal.
:::

2. **Why is a global descriptor both a strength and a limit?**

:::answer Answer
It has no cutoff, so long-range and collective effects inside the trained molecule are captured, and no unphysical partition into atoms is imposed. But the input dimension is tied to the number of atoms, so the model cannot be applied to a larger system, and the data needed grow with size because every collective configuration must be sampled.
:::

**Read next.** Chmiela et al., *Science Advances* 3, e1603015 (2017); *Nature Commun.* 9, 3887 (2018). Sauceda et al., "BIGDML", *Nature Commun.* 13, 3733 (2022). Jinnouchi, Karsai and Kresse, *Phys. Rev. B* 100, 014105 (2019). VASP Wiki, "Machine learning force field calculations".
