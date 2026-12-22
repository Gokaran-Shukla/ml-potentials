---
title: "MACE: Higher Body Order in Few Layers"
part: Part III · Graph and Equivariant Networks
focus: ★★★ Essential
time: 7 h
summary: The model that merged the atomic cluster expansion with message passing. Every equation from the edge features to the readout, why two layers are enough, how many-body messages are symmetrised, what the hyperparameters mean, and complete training and deployment commands. Project - a one-layer MACE built in NumPy and fitted to silicon.
---

NequIP sends two-body messages and needs four to six layers for high accuracy. ACE has high body order but no message passing. MACE (Batatia et al., 2022) uses ACE to build **many-body messages**, so that two layers are enough.

## 13.1 The construction, equation by equation

Node state: $h^{(t)}_{i,kLM}$, with channel $k = 1\dots K$ and $L\le L_{max}$. Start: $h^{(0)}_{i,k00} = \sum_zW_{kz}\delta_{zz_i}$.

**1. Radial basis and one-particle functions.** With $j_0^n$ the Bessel functions and $f_{cut}$ the polynomial envelope,

$$R^{(t)}_{k\eta l_1l_2l_3}(r_{ij}) = \mathrm{MLP}\big(\{j_0^n(r_{ij})f_{cut}(r_{ij})\}_n\big),$$

$$\phi^{(t)}_{ij,k\eta l_3m_3} = \sum_{l_1l_2m_1m_2}C^{l_3m_3}_{\eta,l_1m_1l_2m_2}\,R^{(t)}_{k\eta l_1l_2l_3}(r_{ij})\,Y_{l_1}^{m_1}(\hat{\mathbf r}_{ij})\,\sum_{\tilde k}W_{k\tilde kl_2}h^{(t)}_{j,\tilde kl_2m_2}.$$

This is the NequIP message. For $t = 0$ only $l_2 = 0$ exists and $\phi_{ij} = R(r)Y_l^m\,h_j$.

**2. Atomic basis**: the sum over neighbours (the density trick),

$$A^{(t)}_{i,kl_3m_3} = \sum_{\tilde k,\eta}w_{k\tilde k\eta l_3}\sum_{j\in\mathcal N(i)}\phi^{(t)}_{ij,\tilde k\eta l_3m_3}.$$

**3. Product basis**: raise to correlation order $\nu$ *within the same channel*,

$$\mathbf A^{(t),\nu}_{i,k\mathbf{lm}} = \prod_{\xi=1}^\nu A^{(t)}_{i,kl_\xi m_\xi}.$$

**4. Symmetrise** to type $(L,M)$ with generalised Clebsch–Gordan coefficients:

$$\mathbf B^{(t),\nu}_{i,\eta_\nu kLM} = \sum_{\mathbf{lm}}\mathcal C^{LM}_{\eta_\nu\mathbf{lm}}\,\mathbf A^{(t),\nu}_{i,k\mathbf{lm}},\qquad\mathcal C^{LM}_{\mathbf{lm}} = C^{L_2M_2}_{l_1m_1l_2m_2}C^{L_3M_3}_{L_2M_2l_3m_3}\cdots$$

**5. Message**: a linear combination with element-dependent weights, $m^{(t)}_{i,kLM} = \sum_\nu\sum_{\eta_\nu}W^{(t)}_{z_ikL,\eta_\nu}\mathbf B^{(t),\nu}_{i,\eta_\nu kLM}$.

**6. Update** (residual): $h^{(t+1)}_{i,kLM} = \sum_{\tilde k}W^{(t)}_{kL\tilde k}m^{(t)}_{i,\tilde kLM}+\sum_{\tilde k}W^{(t)}_{kz_iL\tilde k}h^{(t)}_{i,\tilde kLM}$.

**7. Readout** of invariant features: $\varepsilon_i = E_0(z_i)+\sum_tR_t\big(h^{(t)}_{i,k00}\big)$, linear for all layers except the last, which uses a small MLP.

:::widget macelayers
:::

### Why the element-wise product in $k$ is enough

A full ACE product mixes all channels, $A_{k_1}A_{k_2}A_{k_3}$: $K^3$ combinations. MACE keeps only $k_1 = k_2 = k_3$, $K$ products. This is a low-rank (canonical polyadic) decomposition of the coefficient tensor:

$$c_{v_1v_2v_3} = \sum_{k=1}^Kw_k\,W_{kv_1}W_{kv_2}W_{kv_3},$$

because $\sum_{v_1v_2v_3}c_{v_1v_2v_3}A_{v_1}A_{v_2}A_{v_3} = \sum_kw_k\big(\sum_vW_{kv}A_v\big)^3$. Any symmetric tensor has such a decomposition for large enough $K$; the mixing $W$ before the product is learned. The same mechanism handles many elements: the channel index absorbs the element index, so cost does not grow with the number of species.

:::exercise Tensor decomposition
Show numerically that channel-wise products represent a full product. Write `cp_eval(A, W, w)` returning $\sum_kw_k(\sum_vW_{kv}A_v)^3$ and `full_eval(A, W, w)` that first builds the tensor $c_{v_1v_2v_3}$ and contracts it.

```python starter
import numpy as np

def cp_eval(A, W, w):
    return 0.0

def full_eval(A, W, w):
    return 1.0
```

```python solution
import numpy as np

def cp_eval(A, W, w):
    return float(w @ (W @ A) ** 3)

def full_eval(A, W, w):
    c = np.einsum("k,ka,kb,kc->abc", w, W, W, W)
    return float(np.einsum("abc,a,b,c->", c, A, A, A))
```

```python tests
import numpy as np
rng = np.random.default_rng(0); A, W, w = rng.standard_normal(6), rng.standard_normal((4, 6)), rng.standard_normal(4)
a, b = cp_eval(A, W, w), full_eval(A, W, w)
check(abs(a) > 1e-3, "result is not zero")
check_close(a, b, "both routes agree", tol=1e-9)
c = np.einsum("k,ka,kb,kc->abc", w, W, W, W)
check_close(c, c.transpose(1, 0, 2), "the implied coefficient tensor is symmetric", tol=1e-12)
```

**Line by line.** The first route costs $O(Kn_v)$, the second $O(n_v^3)$. The interaction coefficients are never stored; only their factors $W$ and $w$ are.
:::

## 13.2 Body order and depth

One MACE layer with correlation $\nu$ gives messages of body order $\nu+1$. In the second layer each factor $A$ contains neighbours' features, which are themselves $(\nu+1)$-body. A product of $\nu$ such factors involves up to $\nu$ neighbours, each bringing $\nu$ more: up to $\nu^2$ further atoms plus $\nu$ neighbours plus the centre,

$$\text{body order after two layers}\le1+\nu+\nu^2 = 13\quad\text{for }\nu = 3 .$$

NequIP ($\nu = 1$) raises the body order by one per layer before nonlinearities. With $\nu = 3$, MACE learning curves are already steep with $L_{max} = 0$: high correlation order partly replaces high $L$ in messages.

**Range**: $T = 2$ layers, $r_c = 5$–6 Å, receptive field 10–12 Å.

:::quiz single
What replaces deep stacks of layers in MACE?
- [ ] A larger cutoff
- [x] Many-body messages built from products of the atomic basis
- [ ] Attention
- [ ] Data augmentation with rotations
> With correlation order 3, each layer creates four-body messages, so two layers reach a body order that two-body message passing needs many layers for.
:::

## 13.3 Hyperparameters and training

| Option | Meaning | Typical |
|---|---|---|
| `--r_max` | Cutoff per layer (Å) | 5.0 molecules, 6.0 solids and layers |
| `--num_interactions` | Layers $T$ | 2 |
| `--num_channels`, `--max_L` | $K$ and $L_{max}$ of messages | 64–128; 0 (fast), 1 (balanced), 2 (accurate) |
| `--max_ell` | $l_{max}$ of the spherical harmonics | 3 |
| `--correlation` | $\nu$ | 3 |
| `--E0s` | Isolated-atom energies | from the `IsolatedAtom` configurations, or a dictionary |

Data go in extended-XYZ files with energy, forces and stress. From VASP:

```python norun
from ase.io import read, write
frames = read("OUTCAR", index=":")                      # or vasprun.xml
for a in frames:
    a.info["REF_energy"] = a.get_potential_energy(force_consistent=True)   # free energy: consistent with the forces
    a.arrays["REF_forces"] = a.get_forces()
    a.info["REF_stress"] = a.get_stress(voigt=False)
    a.info["config_type"] = "rattled_monolayer"
    a.calc = None
write("train.xyz", frames, format="extxyz")
```

```bash
# from scratch
mace_run_train --name="MoS2" --train_file="train.xyz" --valid_fraction=0.05 --test_file="test.xyz" \
  --energy_key="REF_energy" --forces_key="REF_forces" --stress_key="REF_stress" \
  --model="MACE" --num_interactions=2 --num_channels=128 --max_L=1 --correlation=3 --r_max=6.0 \
  --E0s="{42: -4.60, 16: -1.08}" --loss="universal" --energy_weight=1 --forces_weight=100 --stress_weight=10 \
  --batch_size=4 --valid_batch_size=8 --max_num_epochs=300 --swa --ema --ema_decay=0.99 --amsgrad \
  --default_dtype="float64" --device=cuda --seed=1
```

Replace the `E0s` with **your** isolated-atom energies, from spin-polarised calculations with the same POTCAR and settings. Module 15 covers fine-tuning of MACE foundation models, usually the better start.

:::warn Energy keys and entropy
VASP prints `free energy TOTEN` and `energy(sigma->0)`. Forces are the derivatives of the **free energy** TOTEN. Training on `energy(sigma->0)` with a large smearing makes energies and forces inconsistent.
:::

## Plan your project: a MACE layer in NumPy

Build steps 1–5 for one layer and one element: $A_{klm}$, invariant products for $\nu = 1,2,3$, then a linear readout fitted to Stillinger–Weber silicon.

**Plan before you code.** Which $(l_1,l_2,l_3)$ give an invariant for $\nu = 3$ with $l\le2$? (All triples that satisfy the triangle rule and have even sum.)

:::answer Full solution with line-by-line explanation
```python
import numpy as np
from mlip import diamond, rattle, StillingerWeber, neighbors, bessel, real_sph_harm, coupling, scatter, random_rotation, ridge, rmse, poly_cutoff

pot, rc, NB, lmax = StillingerWeber(), 4.0, 8, 2
sl = [slice(l * l, (l + 1) ** 2) for l in range(lmax + 1)]
triples = [(a, b, c) for a in range(lmax + 1) for b in range(a, lmax + 1) for c in range(b, lmax + 1) if abs(a - b) <= c <= a + b and (a + b + c) % 2 == 0]
CG = {t: coupling(*t) for t in triples}

def atomic_basis(s):
    """A[i, n, lm] = sum_j R_n(r_ij) Y_lm(r_ij): one pass over the neighbours."""
    i, j, D, d = neighbors(s, rc)
    return scatter(i, bessel(d, NB, rc)[:, :, None] * real_sph_harm(D, lmax)[:, None, :], len(s))

def features(s, W, nu):
    A = np.einsum("inm,nk->ikm", atomic_basis(s), W)                      # learned channel mixing
    B = [A[:, :, 0]]                                                       # nu = 1: l = 0
    if nu >= 2: B += [(A[:, :, sl[l]] ** 2).sum(-1) for l in range(lmax + 1)]
    if nu >= 3: B += [np.einsum("abc,ika,ikb,ikc->ik", CG[t], A[:, :, sl[t[0]]], A[:, :, sl[t[1]]], A[:, :, sl[t[2]]]) for t in triples]
    return np.hstack(B)                                                    # (atoms, features)

rng = np.random.default_rng(0); K = 48; W = rng.standard_normal((NB, K)) / np.sqrt(NB)
s0 = rattle(diamond(), 0.1); R = random_rotation(2)
print("triples (l1, l2, l3):", triples)
print("invariance error of all features:", f"{np.abs(features(s0, W, 3) - features(s0.copy(pos=s0.pos @ R.T, cell=s0.cell @ R.T), W, 3)).max():.1e}")

make = lambda k: rattle(diamond(5.431 * (1 + 0.03 * np.sin(k))), 0.12, seed=k)
S = [make(k) for k in range(900)]; E = np.array([pot.energy(s) / 8 for s in S]); Ab = np.array([atomic_basis(s) for s in S])
def feats_all(nu):
    A = np.einsum("sinm,nk->sikm", Ab, W); B = [A[..., 0]]
    if nu >= 2: B += [(A[..., sl[l]] ** 2).sum(-1) for l in range(lmax + 1)]
    if nu >= 3: B += [np.einsum("abc,sika,sikb,sikc->sik", CG[t], A[..., sl[t[0]]], A[..., sl[t[1]]], A[..., sl[t[2]]]) for t in triples]
    return np.concatenate(B, -1).mean(1)
print(f"spread of energies {1000 * E.std():.0f} meV/atom")
for nu in (1, 2, 3):
    X = np.column_stack([np.ones(len(S)), feats_all(nu)]); c = ridge(X[:700], E[:700], 1e-9)
    print(f"correlation order {nu}: {X.shape[1]:4d} features, test energy RMSE {1000 * rmse(X[700:] @ c, E[700:]):6.2f} meV/atom")
```

**Atomic basis.** One pass over the neighbours, whatever the correlation order.

**Mixing then products.** `W` plays the role of $W_{k\tilde k}$; here it is random, and only the readout is fitted. Random mixing already spans many products because of the decomposition in 13.1; training $W$ makes far fewer channels sufficient.

**Results.** Order 2 adds the angular information that Stillinger–Weber needs and lowers the error strongly. Order 3 is not needed by a three-body reference potential, so it gives little or no gain with energies only. For DFT data it matters.
:::

## 13.4 Running MACE

```python norun
from ase.io import read
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE
from mace.calculators import MACECalculator
atoms = read("POSCAR")
atoms.calc = MACECalculator(model_paths="MoS2.model", device="cuda", default_dtype="float64")
FIRE(FrechetCellFilter(atoms, mask=[1, 1, 0, 0, 0, 1])).run(fmax=1e-4)     # relax only the in-plane cell of a layer
```

For LAMMPS use the MACE–Kokkos or ML-IAP interface with a converted model. `cuEquivariance` accelerates the tensor products on NVIDIA GPUs. Use float64 for phonons and relaxations, float32 for MD.

## Applicability in 2D and 3D

- **3D**: among the most accurate per training structure; standard for liquids, solids, catalysis, alloys and defects.
- **2D**: 50–300 well-chosen structures give phonons with errors of a few cm⁻¹. Use `r_max` 6 Å for TMDs so that two layers of message passing cover the slab thickness and the next layer. Set the cell filter mask to protect the vacuum, as above.
- **Cost**: roughly $10^5$ atoms on one modern GPU; about 10–100 times slower than NEP.

:::quiz multi
Which settings are sensible for phonons of a monolayer with MACE?
- [x] `default_dtype="float64"`
- [x] Including small-displacement configurations with small forces in the training set
- [ ] Relaxing the full 3D cell including the vacuum
- [x] Relaxing to forces below about 10⁻⁴ eV/Å before computing force constants
> Relaxing the vacuum has no physical meaning and can collapse the cell. Residual forces and float32 noise produce artificial imaginary modes near Γ.
:::

## Review quiz

:::quiz single
The correlation order ν in MACE sets
- [x] how many copies of the atomic basis are multiplied
- [ ] the number of elements
- [ ] the number of layers
- [ ] the batch size
> Body order of messages is ν + 1.
:::

:::quiz single
Channel-wise products instead of full products correspond to
- [ ] a smaller cutoff
- [x] a low-rank decomposition of the coefficient tensor
- [ ] a loss of rotation invariance
- [ ] removing angular terms
> Canonical polyadic form with learned factors.
:::

:::quiz multi
Forces from VASP are consistent with
- [x] energies used as training labels only if the same quantity is chosen
- [ ] the total energy without entropy
- [x] the free energy TOTEN
- [ ] energy(sigma→0) for any smearing
> Forces are derivatives of the electronic free energy.
:::

:::quiz single
MACE with two layers and $r_c$ = 6 Å has a receptive field of
- [ ] 3 Å
- [x] 12 Å
- [ ] 6 Å
- [ ] 36 Å
> T·r_c.
:::

:::quiz single
Which option raises the angular resolution of messages between layers?
- [ ] ema_decay
- [ ] batch_size
- [ ] E0s
- [x] max_L
> max_L sets the highest equivariant order of node features.
:::

## Challenge questions

1. **Count the paths.** For $\nu = 3$, $l\le3$, list the invariant triples with even sum.

:::answer Answer
(0,0,0), (0,1,1), (0,2,2), (0,3,3), (1,1,2), (1,2,3), (2,2,2), (2,3,3): eight. The triple (1,1,1) satisfies the triangle rule but has odd sum: it is the triple product $\mathbf a\cdot(\mathbf b\times\mathbf c)$, a pseudoscalar that changes sign under inversion, and it also vanishes for identical factors.
:::

2. **Is MACE local?** Can MACE be parallelised by domain decomposition?

:::answer Answer
Its receptive field is $2r_c$, so a ghost region of 10–12 Å is needed, or a communication of node features between the two layers. It is semi-local: better than deep networks (4–6 layers), worse than Allegro or ACE.
:::

**Read next.** Batatia et al., "MACE", NeurIPS 2022 (arXiv:2206.07697); "The design space of E(3)-equivariant atom-centred interatomic potentials", *Nature Mach. Intell.* 7, 56 (2025). Kovács et al., *J. Chem. Phys.* 159, 044118 (2023). MACE documentation: mace-docs.readthedocs.io.
