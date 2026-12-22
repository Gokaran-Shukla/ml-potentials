---
title: "Universal Potentials, Benchmarks and Fine-Tuning"
part: Part III · Graph and Equivariant Networks
focus: ★★★ Essential
time: 6 h
summary: One model for the whole periodic table. The datasets and what they contain, how Matbench Discovery scores are computed, the softening of early models explained with a derivation, how good they are for layers, and fine-tuning, multihead replay, LoRA and delta-learning with mathematics and commands.
---

A universal (foundation) potential is trained once on millions of DFT calculations over about 89 elements. You download it and run MD in five minutes. This module explains what these models know, where they fail, and how to adapt them.

## 15.1 The data decide

| Dataset | Content | Size (approx.) | Level |
|---|---|---|---|
| MPtrj | Relaxation paths of Materials Project crystals | 1.6 million | PBE/PBE+U |
| Alexandria, sAlex | Relaxations of hypothetical crystals; includes 2D and 1D sets | 10⁷ | PBE |
| OMat24 | Rattled, high-temperature and strained bulk crystals | 1.1 × 10⁸ | PBE/PBE+U, newer pseudopotentials |
| MatPES | Carefully sampled MD structures | 4 × 10⁵ | PBE and r²SCAN |
| OC20/OC22 | Adsorbates on surfaces | 10⁸ | RPBE / PBE+U |
| SPICE, OMol25 | Molecules, electrolytes, metal complexes | 10⁶–10⁸ | ωB97M family |
| MAD | Compact mix of bulk, surfaces, clusters, 2D | 10⁵ | PBEsol |

Names carry the data: "MP" (MPtrj), "MPA" (MPtrj + sAlex), "OAM" (OMat24, then sAlex + MPtrj), "OMAT" (OMat24 only).

:::warn Do not mix levels of theory
OMat24 uses different pseudopotentials from the Materials Project, so total energies differ by element-dependent amounts. +U corrections apply only to certain oxides and fluorides. An energy above hull computed with an OMAT-only model and Materials Project reference energies is meaningless. Compute *all* competing phases with the same model.
:::

## 15.2 How models are ranked: Matbench Discovery

Take about 2.5 × 10⁵ hypothetical crystals, relax each with the model, and predict whether it lies on the convex hull. From true positives TP, false positives FP and false negatives FN,

$$P = \frac{TP}{TP+FP},\quad R = \frac{TP}{TP+FN},\quad F_1 = \frac{2PR}{P+R} .$$

$\kappa_{SRME}$ measures errors of the lattice thermal conductivity, mode by mode, for 103 crystals (0 is perfect, 2 the worst), and RMSD the deviation of relaxed structures. They are combined as

$$\mathrm{CPS} = 0.5\,F_1+0.4\,\Big(1-\frac{\kappa_{SRME}}2\Big)+0.1\,\Big(1-\frac{\mathrm{RMSD}}{0.15\,\text Å}\Big).$$

:::exercise The combined performance score
Write `cps(tp, fp, fn, ksrme, rmsd)`; clamp the last two terms' brackets to be at least zero.

```python starter
def cps(tp, fp, fn, ksrme, rmsd):
    return 0.0
```

```python solution
def cps(tp, fp, fn, ksrme, rmsd):
    f1 = 2 * tp / (2 * tp + fp + fn)
    return 0.5 * f1 + 0.4 * max(0, 1 - ksrme / 2) + 0.1 * max(0, 1 - rmsd / 0.15)
```

```python tests
check(abs(cps(100, 0, 0, 0, 0) - 1) < 1e-12, "a perfect model scores 1")
check(abs(cps(924, 76, 76, 0.176, 0.062) - 0.885) < 2e-3, "F1 = 0.924, kappa_SRME = 0.176, RMSD = 0.062 give about 0.885")
check(abs(cps(0, 5, 5, 3.0, 0.4)) < 1e-12, "the worst model scores 0, not a negative number")
```

**Line by line.** $F_1 = 2TP/(2TP+FP+FN)$ follows by inserting $P$ and $R$. The second test uses published values of a 2026 model.
:::

**Late 2026.** The leading models reach $F_1\approx0.91$–0.935 and $\kappa_{SRME}\approx0.12$–0.13. The top group contains DPA-4.1, TACE variants, EquiformerV3, GRACE-3L and PET, with 5 million to several hundred million parameters. Rankings change monthly: check the live leaderboard. And remember what is measured: *bulk inorganic crystals near equilibrium*. The ranking says little about surfaces, layers, molecules or high temperature.

:::quiz single
Model A has $F_1 = 0.93$ and $\kappa_{SRME} = 1.6$; model B has $F_1 = 0.88$ and $\kappa_{SRME} = 0.2$. Which would you use for thermal transport?
- [ ] A, it finds more stable crystals
- [x] B, its second and third derivatives are far better
- [ ] Both are equivalent
- [ ] Neither can be used for thermal transport
> κ_SRME tests force constants. A high F1 can be reached by a model with a rough energy surface and direct forces.
:::

## 15.3 Softening: why early universal models give low phonon frequencies

CHGNet, M3GNet and MACE-MP-0 systematically *underestimate* forces and curvature away from equilibrium (Deng et al., 2025).

**Origin.** MPtrj contains relaxation paths, with most points near minima, few high-energy configurations. Regression with a prior shrinks what the data determine poorly. From Module 03, along a feature direction with singular value $\sigma_k$, the fitted coefficient is

$$c_k = \frac{\sigma_k^2}{\sigma_k^2+\lambda}\,c_k^{true}<c_k^{true}.$$

Curvature at large displacement is rarely sampled ($\sigma_k$ small), so it is underestimated, never overestimated on average: a **systematic** error.

**Consequence.** Because it is systematic, it can be corrected with few data. If $\mathbf F^{model}\approx s\,\mathbf F^{DFT}$ with one slope $s<1$, then frequencies scale as $\sqrt s$, and a handful of DFT forces determine $s$. This explains why fine-tuning with 10–100 structures works so well. Models trained on OMat24 with rattled structures show much less softening.

```python
import numpy as np
from mlip import diamond, rattle, StillingerWeber, power_spectrum, design_matrix, targets, ridge, LinearPotential, phonon_bands
pot = StillingerWeber(); desc = lambda s, grad=True: power_spectrum(s, 4.0, 5, 2, grad=grad, n3=4)
a0 = 5.431; near = [rattle(diamond(a0 * (1 + 0.004 * np.sin(k))), 0.02, k) for k in range(30)]
def slope(m, amp):
    S = [rattle(diamond(a0), amp, 700 + k) for k in range(10)]
    x = np.concatenate([pot.compute(s)[1].ravel() for s in S]); y = np.concatenate([m.compute(s)[1].ravel() for s in S]); return (x @ y) / (x @ x)
far = [rattle(diamond(a0), 0.15, 300 + k) for k in range(5)]
print("training set                         slope of F(model) vs F(true) at displacement 0.02, 0.10, 0.20 A")
for name, S, lam in (("near-equilibrium only, strong prior", near, 3e-2), ("same + 5 strongly rattled          ", near + far, 3e-4)):
    m = LinearPotential(desc, ridge(design_matrix(S, desc), targets(S, pot), lam))
    print(f"{name}  ", "  ".join(f"{slope(m, a):.3f}" for a in (0.02, 0.10, 0.20)))
```

## 15.4 Universal models for layers

- A benchmark across dimensionalities (Benedini et al., 2025) found that accuracy degrades from 3D to 2D to 1D to 0D, while the best models still reach position errors of 0.01–0.02 Å and energy errors below 10 meV/atom.
- For 2D mechanics and phonons (Mortazavi et al., November 2026) state-of-the-art models, in particular eSEN-30M-OAM, are sometimes better than custom potentials trained passively.
- **Dispersion**: PBE training data contain no van der Waals attraction. Multilayers need D3 on top (`mace_mp(dispersion=True)`), or a model trained on dispersion-inclusive data. Do not add D3 to a model whose data already contain it.
- **Quick test for a new monolayer**: relax; compare lattice constant (target 1 %) and in-plane stiffness; compute phonons; compare forces for 5–10 rattled supercells with DFT, component by component.

## 15.5 Fine-tuning

Start from pre-trained weights $\theta_0$ and minimise $\mathcal L_{new}(\theta)$ on a small dataset.

**Why it works.** To second order around $\theta_0$, gradient descent with learning rate $\eta$ for $n$ steps moves the component along eigenvector $k$ of the Hessian (curvature $\lambda_k$) by the fraction $1-(1-\eta\lambda_k)^n$. Directions that the new data constrain strongly are updated, others keep their pre-trained values. Early stopping is therefore equivalent to a ridge prior *centred on $\theta_0$* with strength $\sim1/(\eta n)$, instead of centred on zero.

**Naive fine-tuning** (all weights, small learning rate) is a strong baseline for a single system. Its danger is **catastrophic forgetting**: unsampled regions, such as short distances or other phases, drift.

**Multihead replay.** Keep the original level of theory as one output head and add a new head for yours. Train on your data and a sample of the original data together, $\mathcal L = \mathcal L_{new}(\theta,\phi_{new})+w\,\mathcal L_{replay}(\theta,\phi_0)$. The shared body must keep satisfying the old data, which preserves stability; the heads absorb differences of functional and reference energies.

**LoRA.** Freeze $W_0$ and learn a low-rank correction $W = W_0+\frac\alpha rBA$ with $A\in\mathbb R^{r\times d_{in}}$, $B\in\mathbb R^{d_{out}\times r}$, starting at $B = 0$. Only $r(d_{in}+d_{out})$ parameters. For equivariant layers $A$ and $B$ act on channels only, separately for each $l$ (Schur's lemma), so symmetry is preserved.

**Delta-learning.** Learn the difference to a cheaper method, $E = E_{base}+\Delta_\theta$. The difference is smoother and smaller than $E$ itself, so fewer data are needed: PBE → HSE/r²SCAN/RPA, or universal model → your functional.

```bash
# naive fine-tuning of a MACE foundation model on your own DFT data
mace_run_train --name="MoS2_ft" --foundation_model="medium-mpa-0" --multiheads_finetuning=False \
  --train_file="train.xyz" --valid_fraction=0.05 --test_file="test.xyz" \
  --energy_key="REF_energy" --forces_key="REF_forces" --stress_key="REF_stress" \
  --energy_weight=10.0 --forces_weight=10.0 --E0s="estimated" --lr=0.001 --weight_decay=0.0 \
  --scaling="rms_forces_scaling" --batch_size=2 --max_num_epochs=50 --ema --ema_decay=0.999 --amsgrad \
  --clip_grad=1.0 --default_dtype="float64" --device=cuda --seed=3
```

`--E0s="estimated"` re-fits reference energies for your settings, which is essential because your total energies differ from the original data. Options change between versions; compare with the fine-tuning guide in the MACE documentation (version 0.3.13 was used here).

:::exercise Ridge regression centred on a pre-trained model
Write `finetune(A, y, c0, lam)` that minimises $|A c-y|^2+\lambda|c-c_0|^2$. This is fine-tuning for a linear model.

```python starter
import numpy as np

def finetune(A, y, c0, lam):
    return c0
```

```python solution
import numpy as np

def finetune(A, y, c0, lam):
    K = A.shape[1]
    return c0 + np.linalg.solve(A.T @ A + lam * np.eye(K), A.T @ (y - A @ c0))
```

```python tests
import numpy as np
rng = np.random.default_rng(0); K = 40
true = rng.standard_normal(K); pre = 0.8 * true + 0.05 * rng.standard_normal(K)      # softened, slightly wrong
A = rng.standard_normal((25, K)); y = A @ true
T = rng.standard_normal((500, K)); err = lambda c: np.sqrt(np.mean((T @ (c - true)) ** 2))
ft, scratch = finetune(A, y, pre, 1.0), finetune(A, y, 0 * pre, 1.0)
check(err(ft) < 0.8 * err(pre), "25 data improve the pre-trained model")
check(err(ft) < 0.5 * err(scratch), "and beat training from scratch on the same data")
check(np.allclose(finetune(A, y, pre, 1e12), pre, atol=1e-6), "an infinitely strong prior returns the pre-trained model")
```

**Line by line.** Substituting $c = c_0+\delta$ turns the problem into ordinary ridge regression for the correction $\delta$ on the *residuals* $y-Ac_0$: fine-tuning is delta-learning in parameter space. With 25 data and 40 unknowns, the 15 undetermined directions keep their pre-trained values instead of being set to zero.
:::

:::quiz multi
You fine-tune a universal model on 60 configurations of a monolayer at 300 K. What must you check before running at 900 K?
- [x] Stability of long MD at the target temperature
- [x] Forces for high-temperature snapshots recomputed with DFT
- [ ] Nothing, the foundation model covers the rest
- [x] Whether E0 or head energies were refitted for your DFT settings
> Fine-tuning can damage regions outside the new data. Replay heads or added high-temperature structures reduce the risk.
:::

## Applicability in 2D and 3D

| Task | 3D | 2D |
|---|---|---|
| Relaxation, screening | Ready to use | Usually fine; vacuum fixed; add D3 for multilayers |
| Harmonic phonons | Good with recent conservative models | Check ZA branch; fine-tune with rippled cells |
| Thermal conductivity | $\kappa_{SRME}$ is a direct guide | Sensitive to ZA scattering: fine-tune |
| Stacking, sliding, moiré | — | Needs meV accuracy: fine-tune on bilayer data |
| Magnetic materials | One energy per structure (no spin input) | Same limitation: see Module 17 |

## Review quiz

:::quiz single
Mixing total energies from an OMat24-only model with Materials Project reference energies is wrong because
- [ ] units differ
- [ ] forces are missing
- [x] pseudopotentials and settings differ, shifting energies per element
- [ ] OMat24 has no oxides
> All phases on a hull must share one energy reference.
:::

:::quiz multi
Which quantities enter the combined performance score of Matbench Discovery?
- [x] RMSD of relaxed structures
- [ ] Number of parameters
- [x] F1
- [x] κ_SRME
> CPS = 0.5, 0.4 and 0.1 weights.
:::

:::quiz single
Softening of early universal models means
- [ ] too large lattice constants only
- [x] systematically underestimated forces and curvatures
- [ ] melting at low temperature by design
- [ ] loss of precision
> Phonon frequencies come out too low.
:::

:::quiz single
In LoRA the matrix B is initialised to zero so that
- [ ] memory is freed
- [ ] gradients vanish
- [ ] the rank is zero for ever
- [x] fine-tuning starts exactly from the pre-trained model
> W = W₀ + (α/r)BA = W₀ at the start.
:::

:::quiz single
Adding D3 to a model trained on dispersion-inclusive data
- [ ] has no effect
- [ ] is always recommended
- [x] counts dispersion twice
- [ ] improves phonons
> Check what the training data contain.
:::

## Challenge questions

1. **From slope to frequency.** A model has force slope 0.85. By how much are phonon frequencies too low?

:::answer Answer
$\omega\propto\sqrt{\Phi}$ and $\Phi$ scales with the forces, so $\omega_{model}/\omega_{DFT} = \sqrt{0.85} = 0.92$: 8 % too low. For the lattice thermal conductivity the effect is larger, because group velocities and scattering rates also change.
:::

2. **Why can a universal model trained only on bulk crystals describe a surface at all?**

:::answer Answer
Locality: the surface atom's environment is an incomplete bulk environment. Distorted and low-density crystals in the data contain partly similar environments, and element embeddings transfer information between chemistries. But the energy of missing neighbours is an extrapolation, so surface energies were systematically underestimated by early models: another form of softening.
:::

**Read next.** Riebesell et al., "Matbench Discovery", *Nature Mach. Intell.* (2025). Batatia et al., "A foundation model for atomistic materials chemistry", arXiv:2401.00096. Barroso-Luque et al., "OMat24", arXiv:2410.12771. Deng et al., "Systematic softening…", *npj Comput. Mater.* 11, 9 (2025). Benedini et al., "Universal machine learning potentials for systems with reduced dimensionality", arXiv:2508.15614. Hu et al., "LoRA", arXiv:2106.09685.
