---
title: "Fitting Energies, Forces and Stresses"
part: Part I · Foundations
focus: ★★★ Essential
time: 6 h
summary: The statistics and optimisation shared by all models. The loss as a likelihood, ridge regression as a Bayesian prior, isolated-atom reference energies, how much information forces carry, reverse-mode differentiation derived from the chain rule, why force training needs a second backward pass, optimisers, learning curves, and honest test sets.
---

Every potential in this course is trained by minimising a loss over DFT data. Linear models solve a matrix equation; networks use gradient descent. This module derives both.

## 3.1 The loss function is a likelihood

Assume that each label equals the model prediction plus independent Gaussian noise: $E_s^{DFT} = E_s(\theta)+\mathcal N(0,\sigma_E^2)$, $F_{s,i\alpha}^{DFT} = F_{s,i\alpha}(\theta)+\mathcal N(0,\sigma_F^2)$. The probability of the data is a product of Gaussians, and minus its logarithm is

$$\mathcal L(\theta) = \sum_s\left[\frac{(E_s-E_s^{DFT})^2}{2\sigma_E^2}+\sum_{i\alpha}\frac{(F_{s,i\alpha}-F^{DFT}_{s,i\alpha})^2}{2\sigma_F^2}+\sum_{\alpha\beta}\frac{(\sigma_{s,\alpha\beta}-\sigma_{s,\alpha\beta}^{DFT})^2}{2\sigma_\sigma^2}\right]+\text{const}.$$

So the weights $w_E, w_F, w_\sigma$ you choose in a training script are inverse variances: they state how accurately you expect to fit each quantity. In practice one divides by the number of atoms,

$$\mathcal L = \frac{w_E}{N_s}\sum_s\left(\frac{\Delta E_s}{N_{at,s}}\right)^2+\frac{w_F}{3\sum N_{at}}\sum|\Delta\mathbf F_i|^2+\frac{w_\sigma}{9N_s}\sum\|\Delta\sigma_s\|^2 ,$$

so that large cells do not dominate the energy term. Many codes replace the square by a **Huber** loss, quadratic for small errors and linear for large ones, which limits the influence of outliers such as unconverged DFT runs.

**A common schedule**: start with a large force weight, then raise the energy weight for the last part of training ("stage two" or SWA in MACE), because energies per atom are a small signal that needs a low learning rate to settle.

## 3.2 Linear models: ridge regression from Bayes' rule

If $E = \sum_i\sum_kc_kB_{ik}$, then both energies and forces are linear in $c$: $F_{j\alpha} = -\sum_kc_k\sum_i\partial B_{ik}/\partial r_{j\alpha}$. Stack all weighted labels into $\mathbf y$ and all descriptor sums and gradients into a design matrix $A$. With noise of unit variance (after weighting) and the prior $c\sim\mathcal N(0,\lambda^{-1}I)$,

$$-\ln p(c|\mathbf y) = \tfrac12|\mathbf y-Ac|^2+\tfrac\lambda2|c|^2+\text{const}.$$

Setting the gradient to zero, $-A^T(\mathbf y-Ac)+\lambda c = 0$:

$$\boxed{\;c = (A^TA+\lambda I)^{-1}A^T\mathbf y\;}$$

With the singular value decomposition $A = U\Sigma V^T$ this reads $c = \sum_k\frac{\sigma_k}{\sigma_k^2+\lambda}\,\mathbf v_k(\mathbf u_k\cdot\mathbf y)$. Directions with $\sigma_k^2\gg\lambda$ are fitted normally; directions the data barely constrain ($\sigma_k^2\ll\lambda$) are switched off instead of blowing up as $1/\sigma_k$. The SVD (or QR) route is also numerically safer, because forming $A^TA$ squares the condition number.

The posterior covariance $(A^TA+\lambda I)^{-1}$ gives an uncertainty for any prediction (Module 18).

:::quiz single
In ridge regression, what happens to a combination of coefficients that the data do not constrain at all ($\sigma_k = 0$)?
- [ ] It diverges
- [x] It is set to zero, the mean of the prior
- [ ] It is set to one
- [ ] It equals the training noise
> The factor σ/(σ²+λ) vanishes when σ = 0, so the prior (mean zero) decides. Without the regulariser the factor 1/σ would amplify noise without limit.
:::

## 3.3 Reference energies

DFT total energies are large (hundreds to thousands of eV per atom for all-electron or some pseudopotential references) and their absolute values have no meaning. Write

$$E = \sum_iE_0(Z_i)+\sum_i\varepsilon_i ,$$

and let the model learn only $\varepsilon$. Two choices for $E_0$:

1. **Isolated-atom DFT energies**, spin-polarised, in a large box. Then $\sum\varepsilon_i$ is the cohesive energy and the model has the correct limit when atoms separate. This is the better choice for dissociation, surfaces and general models.
2. **Least-squares averages**: solve $\min\sum_s(E_s-\sum_Zn_{sZ}E_0(Z))^2$, where $n_{sZ}$ counts atoms. Convenient, but the vacuum limit is not physical. If all structures have the same composition the problem is singular: only the sum is determined.

:::exercise Reference energies by least squares
Write `fit_e0(counts, E)` returning the per-species energies that minimise $|{\rm counts}\cdot E_0-E|^2$, using the minimum-norm solution when the system is singular.

```python starter
import numpy as np

def fit_e0(counts, E):
    return np.zeros(np.shape(counts)[1])
```

```python solution
import numpy as np

def fit_e0(counts, E):
    return np.linalg.lstsq(np.asarray(counts, float), np.asarray(E, float), rcond=None)[0]
```

```python tests
import numpy as np
counts = np.array([[1, 2], [2, 2], [4, 1], [3, 5]]); true = np.array([-10.5, -4.2])
check_close(fit_e0(counts, counts @ true), true, "recovers E0 for Mo and S from varied compositions", tol=1e-8)
same = np.array([[1, 2], [2, 4], [4, 8]])
e = fit_e0(same, same @ true)
check_close(same @ e, same @ true, "fixed composition: the total is still reproduced", tol=1e-8)
check(np.linalg.norm(e - true) > 0.1, "fixed composition MoS2 cannot determine the two energies separately")
```

**Line by line.** `lstsq` uses the SVD and returns the minimum-norm solution for singular systems. The last test is a practical warning: from data at a single composition, formation energies of defects or other phases cannot be predicted, because the split between Mo and S energies is arbitrary.
:::

## 3.4 How much do forces help?

A structure with $N$ atoms gives 1 energy and $3N$ forces (minus 3 for momentum conservation). A smooth function sampled with gradients is known much better than one sampled by values. The experiment below fits the same linear model with and without forces.

```python
import numpy as np
from mlip import diamond, rattle, StillingerWeber, power_spectrum, design_matrix, targets, ridge, LinearPotential, rmse

pot = StillingerWeber()
desc = lambda s, grad=True: power_spectrum(s, 4.2, 5, 3, grad=grad, n3=3)
make = lambda k, amp: rattle(diamond(5.431 * (1 + 0.03 * np.sin(k))), amp, seed=k)
test = [make(1000 + k, 0.12) for k in range(20)]
Et = np.array([pot.energy(s) / len(s) for s in test]); Ft = np.concatenate([pot.compute(s)[1].ravel() for s in test])

print("structures   energies only: E, F error      energies + forces: E, F error   (meV/atom, meV/A)")
for n in (5, 10, 20, 40):
    train = [make(k, 0.12) for k in range(n)]
    out = []
    for use_f in (False, True):
        A = design_matrix(train, desc, forces=use_f, w_e=10.0); y = targets(train, pot, forces=use_f, w_e=10.0)
        m = LinearPotential(desc, ridge(A, y, 1e-6))
        res = [m.compute(s) for s in test]
        out += [1000 * rmse([r[0] / len(s) for r, s in zip(res, test)], Et), 1000 * rmse(np.concatenate([r[1].ravel() for r in res]), Ft)]
    print(f"{n:6d}        {out[0]:8.1f} {out[1]:8.0f}                {out[2]:8.2f} {out[3]:8.1f}")
```

With forces, five structures give a force error six times smaller than twenty structures without, and four times smaller than forty. The remaining error is the *model* error: the chosen basis cannot represent the Stillinger–Weber function exactly, and more data does not help.

## 3.5 Reverse-mode differentiation

Networks are compositions $\mathcal L = f_K\circ\dots\circ f_1(x)$ with $x_k = f_k(x_{k-1})$ and Jacobians $J_k = \partial x_k/\partial x_{k-1}$. The gradient is

$$\nabla_x\mathcal L = J_1^TJ_2^T\cdots J_K^T\,1 .$$

Multiply from the **right** (from the output): each step is a matrix–vector product, and the total cost is a small constant (about 2–4) times the cost of evaluating $\mathcal L$, **independent of the number of inputs**. Multiplying from the left costs one pass per input: for forces on $N$ atoms, $3N$ passes. This is why all energy-conserving MLIPs get forces by one backward pass. Each primitive needs only its rule for $\bar x = J^T\bar y$:

| Operation | Adjoint |
|---|---|
| $y = a+b$ | $\bar a = \bar y$, $\bar b = \bar y$ |
| $y = ab$ | $\bar a = \bar yb$, $\bar b = \bar ya$ |
| $Y = AB$ | $\bar A = \bar YB^T$, $\bar B = A^T\bar Y$ |
| $y = \phi(x)$ | $\bar x = \bar y\,\phi'(x)$ |
| Sum over neighbours $y_i = \sum_{j\in i}x_{ij}$ | $\bar x_{ij} = \bar y_i$ (gather) |
| Gather $x_{ij} = h_j$ | $\bar h_j = \sum_i\bar x_{ij}$ (scatter) |

**Force training needs second derivatives.** The force loss contains $\mathbf F = -\nabla_{\mathbf r}E(\theta)$, so its parameter gradient is

$$\frac{\partial\mathcal L_F}{\partial\theta} = -2w_F\sum_{j\alpha}\Delta F_{j\alpha}\,\frac{\partial^2E}{\partial\theta\,\partial r_{j\alpha}} .$$

The full mixed Hessian is never formed. Define the scalar $S(\theta) = \sum\Delta F_{j\alpha}\,\partial E/\partial r_{j\alpha}$ with $\Delta F$ held fixed and differentiate it once more: a "double backward". It also shows that the activation function must be twice differentiable. With ReLU, $\phi'' = 0$ almost everywhere and the energy has kinks; use tanh, SiLU or softplus.

The course library contains a 100-line automatic-differentiation engine, `Tensor`, whose backward rules are themselves made of `Tensor` operations, so gradients can be differentiated again:

```python
import numpy as np
from mlip import Tensor, grad

x = Tensor(np.array([0.3, -0.7, 1.1]))
theta = Tensor(np.array([0.5, 1.5, -0.4]))
E = ((x * theta).tanh() * x).sum()                 # a toy "energy"
(dEdx,) = grad(E, [x])                              # minus the "forces"
loss = ((dEdx + 1.0) ** 2).sum()                    # a force-matching loss
(g,) = grad(loss, [theta])                          # needs d2E / dx dtheta

def loss_of(t):
    T = Tensor(t); return ((grad(((x * T).tanh() * x).sum(), [x])[0].data + 1.0) ** 2).sum()
num = [(loss_of(theta.data + d) - loss_of(theta.data - d)) / 2e-6 for d in 1e-6 * np.eye(3)]
print("double backward     :", np.round(g.data, 6))
print("finite differences  :", np.round(num, 6))
```

:::quiz multi
Why do MLIP networks avoid the ReLU activation?
- [x] Its second derivative is zero almost everywhere, so the force loss gives poor gradients
- [x] The energy has kinks, so forces are discontinuous
- [ ] ReLU cannot be evaluated on a GPU
- [ ] ReLU breaks rotational invariance
> Invariance depends on the inputs, not on the activation. The problem is smoothness.
:::

## 3.6 Optimisers

Stochastic gradient descent uses a minibatch gradient $g_t$. **Adam** keeps running averages of the gradient and of its square,

$$m_t = \beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t = \beta_2v_{t-1}+(1-\beta_2)g_t^2,\quad\theta_t = \theta_{t-1}-\eta\,\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon} .$$

The corrections $1-\beta^t$ remove the bias from starting at zero: unrolling the recursion for a constant gradient gives $m_t = (1-\beta_1)\sum_{k<t}\beta_1^kg = (1-\beta_1^t)g$. Other common ingredients: **exponential moving average** of the weights (averages out minibatch noise), learning-rate decay on plateau or cosine schedule, gradient clipping, and quasi-Newton methods (L-BFGS, Kalman filters in some Behler–Parrinello codes) for small networks.

## 3.7 Learning curves and honest tests

For many models the test error falls as a power law, $\epsilon(n)\approx an^{-b}$ until it saturates at the model error. On a log–log plot, a **shifted** line means a better prefactor (better physics built in) and a **steeper** line means a more informative representation. Plotting this curve tells you whether to buy more data or a bigger model.

:::widget learningcurve
:::

**Test-set rules.**

1. Never split consecutive MD snapshots at random between training and test: neighbouring frames are nearly identical, and the test error measures memory. Split by trajectory, temperature or phase.
2. Report RMSE and MAE; RMSE reveals rare large errors.
3. Compare the force error with the typical force: 50 meV/Å is excellent for a liquid at 2000 K and useless for graphene phonons.
4. Test *properties*: relaxed lattice constants, phonons, elastic constants, defect energies, stable MD.

:::exercise Learning-curve analysis
Write `learning_curve(n, err)` that fits $\epsilon = an^{-b}$ by a straight line in log–log space and returns `(a, b)`, and `data_needed(a, b, target)` giving the number of structures needed to reach a target error (round up).

```python starter
import numpy as np

def learning_curve(n, err):
    return 1.0, 0.0

def data_needed(a, b, target):
    return 0
```

```python solution
import numpy as np

def learning_curve(n, err):
    slope, icpt = np.polyfit(np.log(n), np.log(err), 1)
    return float(np.exp(icpt)), float(-slope)

def data_needed(a, b, target):
    return int(np.ceil((a / target) ** (1 / b) - 1e-9))
```

```python tests
import numpy as np
n = np.array([50, 100, 200, 400, 800]); err = 300 * n ** -0.5
a, b = learning_curve(n, err)
check_close([a, b], [300, 0.5], "recovers prefactor and exponent", tol=1e-6)
check(data_needed(300, 0.5, 10) == 900, "300 n^-0.5 = 10 needs 900 structures")
check(data_needed(300, 0.25, 10) == 810000, "with half the exponent it needs 810 000")
```

**Line by line.** Taking logarithms turns the power law into $\ln\epsilon = \ln a-b\ln n$. Inverting gives $n = (a/\epsilon)^{1/b}$: halving the exponent squares the data requirement, which is why data-efficient equivariant models (Module 12) changed the field.
:::

## Applicability in 2D and 3D

- **Force scale.** In-plane forces in rattled 2D crystals are eV/Å, out-of-plane restoring forces are 10–100 times smaller. A single force RMSE hides this. Report $F_x, F_y$ and $F_z$ errors separately, and consider a larger weight for low-force configurations.
- **Stress.** For 2D train on virials (eV), not on volume-normalised stress, or fix $L_z$ in all cells.
- **Energy references.** Interlayer binding is 10–60 meV/atom; an energy error of 5 meV/atom that is acceptable for a bulk alloy destroys a stacking-energy landscape with corrugation of a few meV/atom.

:::quiz single
Your test error on snapshots drawn at random from one 10 ps trajectory is 1 meV/atom. The model fails in a new MD run. Most likely explanation?
- [x] The test frames were nearly copies of training frames, so the error was not a test of generalisation
- [ ] The Adam optimiser has a bug
- [ ] 1 meV/atom is too large for MD
- [ ] Forces were trained with too small a weight, which always causes this
> Correlated splits are the most common mistake in MLIP work. Hold out whole trajectories or whole classes of structure.
:::

## Review quiz

:::quiz single
Doubling the assumed force noise $\sigma_F$ changes the force weight by a factor
- [ ] 4
- [x] 1/4
- [ ] 1/2
- [ ] 2
> Weights are inverse variances.
:::

:::quiz multi
Which statements about reverse-mode differentiation are correct?
- [x] Intermediate results of the forward pass must be stored
- [ ] It needs one pass per atom
- [x] Training on forces needs a second differentiation
- [x] All forces cost a small constant times one energy evaluation
> Memory for intermediates is the price of reverse mode.
:::

:::quiz single
Isolated-atom reference energies are preferred to fitted averages because
- [ ] DFT cannot compute averages
- [ ] they reduce the number of parameters
- [x] the model then has the correct limit for separated atoms
- [ ] they are always negative
> This matters for dissociation, vapour, adsorption and surfaces.
:::

:::quiz single
A learning curve has become flat at 40 meV/Å. More data of the same type will
- [ ] halve the error
- [ ] increase the cutoff
- [x] not help: the model or the labels limit the accuracy
- [ ] make the model non-conservative
> The plateau is the model bias or label noise.
:::

:::quiz single
Why is the SVD preferred to solving the normal equations directly?
- [ ] The SVD is cheaper
- [ ] The SVD needs no regularisation
- [ ] The normal equations have no solution
- [x] Forming $A^TA$ squares the condition number
> κ(AᵀA) = κ(A)², so half of the digits are lost.
:::

## Challenge questions

1. **Energy or force weight?** With $N = 64$ atoms, $\sigma_E = 1$ meV/atom and $\sigma_F = 30$ meV/Å, what weights does the likelihood give?

:::answer Answer
The likelihood uses inverse variances: for energy per atom $1/\sigma_E^2 = 10^6$ eV⁻² and for forces $1/\sigma_F^2 = 1.1\times10^3$ (Å/eV)², a ratio of about 900. Summed over the data, one structure contributes one energy and 192 force terms, so each contributes about $1$ and $192$ in units of "expected loss at the noise level": forces still dominate the information, while the energy term fixes what forces cannot see, the relative energies of disconnected basins (different phases, defects).
:::

2. **Force-only training.** Can a potential be trained on forces only? What is lost?

:::answer Answer
Yes, up to one constant per connected region of configuration space, since $E$ is the line integral of $\mathbf F$. Differences between structures connected by sampled paths are recovered with an error that accumulates along the path. Relative energies of phases, compositions or defects that are not connected by the data are undetermined. That is why at least a small energy weight, and structures of every phase, are needed.
:::

**Read next.** Kingma and Ba, "Adam" (arXiv:1412.6980). Baydin et al., "Automatic differentiation in machine learning: a survey", *JMLR* 18, 1 (2018). Jacobs et al., "A practical guide to machine learning interatomic potentials: status and future", arXiv:2503.09814 (2025).
