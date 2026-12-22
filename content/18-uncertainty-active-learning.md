---
title: "Uncertainty and Active Learning"
part: Part IV · Beyond Short-Range Energies
focus: ★★★ Essential
time: 6 h
summary: Knowing when not to trust the model. Committees, Bayesian linear regression and Gaussian-process variance, the D-optimality extrapolation grade derived, calibration and conformal prediction, and the loop that turns uncertainty into data. Project - an active-learning loop that finds its own training set in molecular dynamics.
---

An MLIP gives a number for any input, however absurd. Uncertainty quantification (UQ) says when the number is meaningful, and active learning uses it to decide which DFT calculation to run next.

## 18.1 Two kinds of uncertainty

- **Aleatoric**: noise in the labels, or information that the inputs lack (spin state, long-range fields). More data of the same type do not help.
- **Epistemic**: lack of data. This is what active learning reduces.

The error can be split for squared loss. For a model $\hat f_D$ trained on random data $D$, with $\bar f = \langle\hat f_D\rangle$ and $y = f+\epsilon$,

$$\langle(y-\hat f_D)^2\rangle = \underbrace{\sigma_\epsilon^2}_{\text{noise}}+\underbrace{(f-\bar f)^2}_{\text{bias}^2}+\underbrace{\langle(\hat f_D-\bar f)^2\rangle}_{\text{variance}} ,$$

since cross terms average to zero. A committee estimates only the *variance*. **Bias is invisible**: ten pair potentials fitted to silicon agree with each other and are all wrong.

## 18.2 Committees

Train $M$ models with different seeds or data subsets. $\bar E = \frac1M\sum_aE_a$, $\sigma_F^2(i) = \frac1{M-1}\sum_a|\mathbf F_{a,i}-\bar{\mathbf F}_i|^2$. DP-GEN calls this the **model deviation** and sorts MD frames:

- $\max_i\sigma_F(i)<\sigma_{lo}$: accurate, skip;
- between $\sigma_{lo}$ and $\sigma_{hi}$ (typically 0.05–0.15 and 0.15–0.35 eV/Å): candidate, label with DFT;
- above $\sigma_{hi}$: failed, unphysical, skip.

The upper limit matters: DFT of nonsense geometries wastes time and distorts the fit.

**Cheap versions**: several output heads on a shared body, last-layer Bayesian regression, or dropout.

## 18.3 Linear models: the posterior variance

From Module 03 the posterior covariance is $\Sigma = \sigma^2(A^TA+\lambda I)^{-1}$, so for a prediction $y_* = \mathbf b\cdot c$,

$$\boxed{\;\mathrm{var}(y_*) = \sigma^2\,\mathbf b^T(A^TA+\lambda I)^{-1}\mathbf b\;}$$

It needs no extra training. For neural networks the same formula with $\mathbf b$ = last-hidden-layer features is a good approximation (last-layer Laplace, LLPR).

**Which new data reduce the uncertainty most?** Adding a row $\mathbf b$ changes the determinant by

$$\det(A^TA+\mathbf b\mathbf b^T) = \det(A^TA)\,\big(1+\mathbf b^T(A^TA)^{-1}\mathbf b\big)$$

(matrix determinant lemma). Maximising the determinant, i.e. minimising the volume of the posterior ellipsoid, is **D-optimal design**: choose the configuration with the *largest predicted variance*.

## 18.4 The extrapolation grade

Choose $m$ rows of the data (as many as coefficients) as an **active set** $A$, square and invertible. If only these were used for training, $c = A^{-1}\mathbf y$ and a new prediction is

$$y_* = \mathbf b^TA^{-1}\mathbf y = \sum_k\gamma_ky_k,\qquad\boldsymbol\gamma^T = \mathbf b^TA^{-1}.$$

It is a combination of training values with weights $\gamma_k$. If all $|\gamma_k|\le1$ no label is amplified: *interpolation* in a generalised sense. **Grade** $\gamma(\mathbf b) = \max_k|\gamma_k|$.

**Connection with the determinant.** Replace row $k$ of $A$ by $\mathbf b$. By Cramer's rule $\det A' = \gamma_k\det A$. So if $|\gamma_k|>1$, swapping increases $|\det A|$. **MaxVol**: repeat swaps with the largest $|\gamma_k|$ until all are $\le1$. The final set has locally maximal volume: it consists of the most extreme, mutually different environments.

:::exercise MaxVol and the extrapolation grade
Write `maxvol(B, tol=1.01)` returning the indices of `m` rows of `B` (n, m) with locally maximal $|\det|$, starting from the given `start` rows, and `grade(b, A)`.

```python starter
import numpy as np

def grade(b, A):
    return 0.0

def maxvol(B, start, tol=1.01):
    return list(start)
```

```python solution
import numpy as np

def grade(b, A):
    return float(np.abs(np.linalg.solve(A.T, b)).max())

def maxvol(B, start, tol=1.01):
    idx = list(start)
    for _ in range(1000):
        G = np.linalg.solve(B[idx].T, B.T).T
        n, k = np.unravel_index(np.argmax(np.abs(G)), G.shape)
        if abs(G[n, k]) <= tol:
            break
        idx[k] = int(n)
    return idx
```

```python tests
import numpy as np
x = np.random.default_rng(0).uniform(-1, 1, 400); B = np.vander(x, 5, increasing=True)
idx = maxvol(B, range(5))
check(abs(np.linalg.det(B[idx])) > 5 * abs(np.linalg.det(B[:5])), "the volume has grown")
check(max(grade(b, B[idx]) for b in B) <= 1.011, "all training environments are interpolated")
f = lambda t: grade(np.vander([t], 5, increasing=True)[0], B[idx])
check(f(0.3) <= 1.01 and f(1.5) > 5, "x = 0.3 is interpolation, x = 1.5 is strong extrapolation")
check(min(x[idx]) < -0.98 and max(x[idx]) > 0.98, "the active set contains the extreme points")
```

**Line by line.** `solve(A.T, b)` computes $A^{-T}\mathbf b = \boldsymbol\gamma$. Each swap multiplies $|\det|$ by $|G_{nk}|>1.01$, and the determinant is bounded, so the loop ends. For polynomials the selected points approach the Fekete points, close to Chebyshev nodes.
:::

:::widget dopt
:::

:::quiz single
An extrapolation grade $\gamma = 40$ is reported for an atom during MD. What does it mean?
- [ ] The force error is 40 meV/Å
- [x] The prediction combines training labels with weights up to 40: errors are strongly amplified and the geometry should be labelled by DFT
- [ ] The structure is 40 % outside the training set
- [ ] The committee has 40 members
> The grade is geometric and dimensionless. It does not give the error, but it is a reliable alarm: above about 10 MD should stop.
:::

## 18.5 Calibration

Predicted standard deviations $\sigma_n$ are often too small (committees share the same bias). **Scale**: with errors $e_n$ on a calibration set, maximise the Gaussian likelihood $-\sum[\ln(\alpha\sigma_n)+e_n^2/2\alpha^2\sigma_n^2]$ over $\alpha$:

$$\alpha^2 = \frac1N\sum_n\frac{e_n^2}{\sigma_n^2}.$$

**Conformal prediction** gives a guarantee without assuming Gaussian errors. Compute scores $s_n = |e_n|/\sigma_n$ on $N$ calibration points and take $\hat q$ as the $\lceil(N+1)(1-\delta)\rceil$-th smallest score. For a new point from the same distribution, $P(|e|\le\hat q\sigma)\ge1-\delta$. *Proof*: by exchangeability the rank of the new score among $N+1$ is uniform. The words "from the same distribution" are the weak point: the guarantee fails exactly when MD leaves the training domain.

:::quiz multi
Ten networks with the same three-body descriptor are trained on the same data. The committee spread is tiny. What can still be wrong?
- [x] All share the bias of the descriptor
- [x] The labels may have a systematic error, such as unconverged k-points
- [ ] Nothing: a small spread proves accuracy
- [x] The spread measures variance, not bias
> Compare with independent DFT calculations for a random sample of MD frames. This is the only complete test.
:::

## Plan your project: a potential that chooses its own data

Start from five nearly perfect silicon cells. Run MD at rising temperature with the current potential, stop when the uncertainty is high, label that frame, refit, continue.

**Plan before you code.** Which quantity triggers the stop? How do you compare with a random selection of the same number of structures?

:::answer Full solution with line-by-line explanation
```python
import numpy as np
from mlip import diamond, rattle, StillingerWeber, power_spectrum, ridge, LinearPotential, rmse, velocities, verlet

ref = StillingerWeber(); desc = lambda s, grad=True: power_spectrum(s, 4.0, 6, 3, grad=grad, n3=4)
wE = 5.0
def rows(s):
    G, dG = desc(s); E, F, _ = ref.compute(s)                             # E, F are the "DFT" labels
    X = np.vstack([wE * np.r_[1, G.mean(0)], np.hstack([np.zeros((24, 1)), -dG.sum(0).reshape(G.shape[1], -1).T])])
    return X, np.r_[wE * E / 8, F.ravel()]

class Model:
    def __init__(self, S):
        D = [rows(s) for s in S]; A, y = np.vstack([d[0] for d in D]), np.concatenate([d[1] for d in D])
        self.sc = np.sqrt((A ** 2).mean(0)) + 1e-12; B = A / self.sc
        self.pot = LinearPotential(desc, ridge(A, y, 1e-6))
        H = B.T @ B; self.C = np.linalg.inv(H + 1e-6 * np.linalg.eigvalsh(H)[-1] * np.eye(len(H)))      # same prior as in ridge
        self.ref = max(self.variance(s) for s in S)                       # largest leverage inside the training set
    def variance(self, s):
        """Largest leverage b^T (A^T A)^-1 b of any atom's environment."""
        b = np.hstack([np.ones((8, 1)), desc(s, False)[0]]) / self.sc
        return float(np.einsum("ik,kl,il->i", b, self.C, b).max())

data = [rattle(diamond(5.431 * (1 + 0.01 * np.sin(k))), 0.01, k) for k in range(5)]; model = Model(data)
thr = 2.0; calls = 5; t_total = 0
print(" T (K)   MD steps   new DFT calls   total")
for T in (300, 600, 1000, 1500, 2000):
    s = diamond(); v = velocities(s, T, seed=T); steps = new = 0
    while steps < 400 and new < 15:
        s2, v2, _ = verlet(s, model.pot, v, 1.0, 10, gamma=0.02, T=T, seed=steps + T)
        if not np.isfinite(s2.pos).all() or model.variance(s2) > thr * model.ref:
            if np.isfinite(s2.pos).all() and ref.energy(s2) / 8 < -2.5:
                data.append(s2); new += 1; calls += 1; model = Model(data)
            else:
                s, v = diamond(), velocities(diamond(), T, seed=steps + 7 * T)
            steps += 10; continue
        s, v = s2, v2; steps += 10
    print(f"{T:6d} {steps:9d} {new:14d} {calls:9d}")
# test on configurations from the reference MD at 1500 K
s = diamond(); v = velocities(s, 1500, 3); test = []
for k in range(25):
    s, v, _ = verlet(s, ref, v, 1.0, 40, gamma=0.02, T=1500, seed=k); test.append(s.copy())
Fr = np.concatenate([ref.compute(s)[1].ravel() for s in test]); err = lambda m: 1000 * rmse(np.concatenate([m.pot.compute(s)[1].ravel() for s in test]), Fr)
s = diamond(); v = velocities(s, 300, 9); passive = data[:5].copy()
for k in range(len(data) - 5):
    s, v, _ = verlet(s, ref, v, 1.0, 40, gamma=0.02, T=300, seed=k); passive.append(s.copy())
print(f"force RMSE at 1500 K (spread {1000 * Fr.std():.0f} meV/A):")
print(f"  initial 5 structures           {err(Model(data[:5])):8.1f} meV/A")
print(f"  active learning, {len(data):3d} structures {err(model):8.1f} meV/A")
print(f"  300 K trajectory, {len(passive):3d} structures{err(Model(passive)):8.1f} meV/A")
```

**Uncertainty.** `variance` is the leverage $\mathbf b^T(A^TA+\lambda)^{-1}\mathbf b$ of the worst atom, the boxed formula without $\sigma^2$. The threshold is relative: stop when it exceeds twice the largest value inside the training set. The prior $\lambda$ must be the same as in the fit; with a much smaller one, feature directions that never matter dominate the variance and every frame looks new.

**Loop.** MD advances in blocks of 10 steps. If the leverage exceeds the threshold, the frame is labelled and the model refitted; a frame with an absurd reference energy is discarded and MD restarts (the "failed" class of section 18.2).

**Results.** A handful of calls is enough, and they happen soon after each increase of temperature. With the same number of labels, the actively chosen set has a clearly lower error at 1500 K than frames taken from a 300 K trajectory, because it contains the large displacements that matter there. The error that remains is the bias of the descriptor, which no amount of active learning removes.
:::

## 18.6 Building a dataset in practice

1. **Seed**: strained and rattled cells of every phase; for 2D add rippled and bent cells and several interlayer distances.
2. **Explore** with MD (NPT, rising $T$), and with *uncertainty-biased* MD: add $-\kappa\,\sigma(\mathbf r)$ to the energy so that the dynamics is pulled to uncertain regions.
3. **Select**: threshold, then farthest-point sampling so that near-duplicates are not all labelled.
4. **Label, fit, repeat** until no candidates remain.
5. **Validate** on properties and on random MD frames.

Tools: DP-GEN, MLIP-2/3, FLARE, pacemaker (`gamma`), ALF, apax, VASP's own scheme.

## Applicability in 2D and 3D

- Uncertainty is per atom, so a large 2D moiré cell can be screened and small periodic cells cut around uncertain atoms (local stacking) for DFT.
- In 2D, tensile strain, tears, edges and adsorbates are the usual blind spots. A cell with atoms leaving the plane at high temperature should trigger labels.
- In layered systems choose descriptors with enough weight at 3–7 Å, or the uncertainty of an unusual stacking will not be noticed.

## Review quiz

:::quiz single
A committee spread estimates
- [ ] the DFT error
- [x] variance but not bias
- [ ] bias but not variance
- [ ] the cutoff error
> All members share the same model form.
:::

:::quiz single
If a row is replaced by a new environment with extrapolation coefficient $\gamma_k$, the determinant of the active set changes by the factor
- [ ] $1+\gamma_k$
- [ ] $\gamma_k^2$
- [x] $\gamma_k$
- [ ] $1/\gamma_k$
> Cramer's rule.
:::

:::quiz multi
Frames above the upper model-deviation threshold are skipped because
- [ ] they are too accurate
- [x] DFT may not converge for them
- [ ] they contain no atoms
- [x] they are often unphysical
> They would also distort the fit.
:::

:::quiz single
Conformal prediction guarantees coverage if
- [x] calibration and new data come from the same distribution
- [ ] the committee has 100 members
- [ ] the model is linear
- [ ] errors are Gaussian
> Exchangeability is the only assumption, and MD can violate it.
:::

:::quiz single
The leverages of the training rows sum to
- [ ] the number of rows
- [ ] the noise variance
- [x] the number of parameters
- [ ] one
> Trace of the hat matrix.
:::

## Challenge questions

1. **Leverage.** Show that the leverages $h_n = \mathbf a_n^T(A^TA)^{-1}\mathbf a_n$ of the training rows sum to the number of parameters.

:::answer Answer
$\sum_nh_n = \mathrm{tr}(A(A^TA)^{-1}A^T) = \mathrm{tr}((A^TA)^{-1}A^TA) = \mathrm{tr}(I_m) = m$. The average leverage is $m/N$: a new row with $h\gg m/N$ is unusual compared with the training set, which gives a natural scale for the threshold.
:::

2. **Why not always label the most uncertain structure?**

:::answer Answer
The most uncertain structures are often unphysical (overlapping atoms, exploded cells): high energy, difficult DFT convergence, irrelevant for thermodynamics. Also, choosing the top $k$ gives near-duplicates. Combine uncertainty with physical weight (Boltzmann factor, MD sampling) and diversity.
:::

**Read next.** Podryabinkin and Shapeev, *Comput. Mater. Sci.* 140, 171 (2017). Zhang et al., "DP-GEN", *Comput. Phys. Commun.* 253, 107206 (2020). Vandermause et al., "FLARE", *npj Comput. Mater.* 6, 20 (2020). Lysogorskiy et al., *Phys. Rev. Mater.* 7, 043801 (2023). Kulichenko et al., *Nature Comput. Sci.* 3, 230 (2023).
