---
title: "Equivariant Potentials: PaiNN, NequIP, SevenNet and Allegro"
part: Part III · Graph and Equivariant Networks
focus: ★★★ Essential
time: 7 h
summary: The equivariant convolution derived and turned into a potential. PaiNN with vectors only, NequIP's tensor-product messages, SevenNet's parallel version, and Allegro's strictly local pair features that scale to millions of atoms. Project - an equivariant potential trained from scratch and compared with the invariant model on the same data.
---

Module 11 gave the rules. Here they become working potentials.

## 12.1 The most general equivariant convolution

We want a message from $j$ to $i$ that is linear in $h_j$ and depends on $\mathbf r_{ij}$: $m_i = \sum_jK(\mathbf r_{ij})h_j$, where the kernel $K$ maps type $l_1$ to type $l_3$. Equivariance requires

$$K(R\mathbf r) = D^{l_3}(R)\,K(\mathbf r)\,D^{l_1}(R)^{-1} .$$

**Solution.** Write $K$ as a vector with index pair $(m_3,m_1)$: it transforms with $D^{l_3}\otimes D^{l_1}$. Decompose into types $l_2$. For each $l_2$ the component $K^{(l_2)}(\mathbf r)$ is an equivariant function of a vector, and by section 11.2 the only such functions are $R(r)Y_{l_2}(\hat{\mathbf r})$. Hence

$$\boxed{\;K_{m_3m_1}(\mathbf r) = \sum_{l_2=|l_1-l_3|}^{l_1+l_3}R_{l_1l_2l_3}(r)\sum_{m_2}C^{l_3m_3}_{l_1m_1,l_2m_2}\,Y_{l_2m_2}(\hat{\mathbf r})\;}$$

The angular part is completely fixed by symmetry. **Only the radial functions $R(r)$ are learned.** This result (tensor field networks, 2018) is the core of NequIP, SevenNet and MACE.

:::quiz single
In an equivariant convolution, what is learned?
- [ ] The Clebsch–Gordan coefficients
- [x] The radial functions and the channel-mixing weights
- [ ] The spherical harmonics
- [ ] The rotation matrices
> The equivariance condition determines the angular dependence; the freedom that remains is one function of distance for each allowed combination (l₁, l₂, l₃) and channel.
:::

## 12.2 NequIP

One interaction block (Batzner et al., 2022):

1. Linear mixing of channels of $h_j$.
2. **Convolution** $m^{(l_3)}_{i,c} = \sum_jR^{c}_{l_1l_2l_3}(r_{ij})\,\big(h_{j,c}^{(l_1)}\otimes Y_{l_2}(\hat{\mathbf r}_{ij})\big)^{(l_3)}$, with $R = \mathrm{MLP}(\text{Bessel}(r))\,u(r)$ and the polynomial envelope $u$.
3. Self-connection: add a linear function of $h_i$ depending on the element.
4. **Gate** nonlinearity.

After 3–5 blocks, the scalars of the last layer give $\varepsilon_i$ (with per-element scale and shift). Typical settings: $l_{max} = 1$–3, 32–128 channels, $r_c = 4$–6 Å.

**Normalisation.** Divide the message sum by $\sqrt{\bar n}$ or $\bar n$, the average number of neighbours. For random messages of unit variance the sum has variance $\bar n$; without the factor, activations grow in proportion to $\sqrt{\bar n}$ at each layer. If a bulk-trained model (with $\bar n\approx60$) meets a monolayer (with $\bar n\approx30$), the factor stays fixed.

**SevenNet** (Park et al., 2024) implements the NequIP architecture with spatial decomposition: instead of enlarging the ghost region to $Tr_c$, processes exchange node features (forward) and gradients (backward) after each layer. SevenNet-0 and its successors are universal models built on this.

## 12.3 PaiNN: equivariance with vectors only

If scalars $s_i\in\mathbb R^K$ and vectors $\mathbf v_i\in\mathbb R^{K\times3}$ are enough, no Clebsch–Gordan machinery is needed (Schütt, Unke and Gastegger, 2021).

**Message**:

$$\Delta s_i = \sum_j\phi_s(s_j)\circ W_s(r_{ij}),\qquad\Delta\mathbf v_i = \sum_j\Big[\mathbf v_j\circ\phi_{vv}(s_j)\circ W_{vv}(r_{ij})+\phi_{vs}(s_j)\circ W_{vs}(r_{ij})\,\hat{\mathbf r}_{ij}\Big].$$

**Update** (within an atom, $U,V$ mix channels):

$$\Delta s_i = \phi_1(\cdot)+\phi_2(\cdot)\circ\langle U\mathbf v_i,V\mathbf v_i\rangle,\qquad\Delta\mathbf v_i = \phi_3(\cdot)\circ U\mathbf v_i .$$

**Check**: scalars receive only scalars and dot products; vectors receive scalars times vectors. Everything is equivariant.

**Angles for free.** After the first message $\mathbf v_i = \sum_ja_j\hat{\mathbf r}_{ij}$. Then $\langle\mathbf v_i,\mathbf v_i\rangle = \sum_{jk}a_ja_k\cos\theta_{jik}$: three-body information at a cost linear in the number of neighbours. This is the $l = 1$ power spectrum of Module 08.

The equivariant family with $l\le1$ includes **EGNN**, **NewtonNet** and **TorchMD-NET**; with rank-2 Cartesian tensors, **TensorNet** ($3\times3$ matrices whose products replace tensor products).

## 12.4 Allegro: equivariant and strictly local

Message passing spoils parallel scaling. Allegro (Musaelian et al., 2023) keeps features on **ordered pairs** $ij$, and never passes information between central atoms:

- a scalar track $x^{ij}$ and an equivariant track $V^{ij}_{c,l}$;
- in each layer, the pair feature is multiplied with a weighted sum over the *same* centre's neighbours,

$$V^{ij,L}\leftarrow V^{ij,L-1}\otimes\Big(\sum_{k\in\mathcal N(i)}w^{ik,L}\,Y(\hat{\mathbf r}_{ik})\Big),$$

- the invariant results update $x^{ij}$ through an MLP; the energy is $E = \sum_i\sum_j\varepsilon_{ij}$.

**Body order.** Each layer multiplies by one more sum over neighbours $k$: after $L$ layers the features contain $L+1$ neighbours, body order $L+2$, and by the nonlinear scalar track even higher.

**Locality.** Every quantity with index $i$ depends only on atoms within $r_c$ of $i$. The ghost region is a single cutoff. Allegro has been run on systems of more than 40 million atoms, including a complete HIV capsid.

:::quiz multi
Compared with NequIP, Allegro
- [x] has a receptive field of one cutoff radius for any number of layers
- [ ] is only invariant
- [x] stores features on pairs of atoms, which needs more memory per atom
- [x] scales to many GPUs with standard domain decomposition
> The price of locality is memory for about 30–60 pair features per atom and no information from beyond the cutoff.
:::

## Plan your project: an equivariant potential from scratch

Train a PaiNN-type potential on exactly the data of Module 10 and compare.

**What to build.** Scalars and vectors with 12 channels, two message layers with an update block, the same optimiser and number of steps. Verify equivariance numerically. Compare in-plane and out-of-plane force errors.

**Plan before you code.** The autodiff engine handles 2-dimensional arrays best. How do you store $\mathbf v$ so that channel mixing is a matrix product? (One answer: three separate arrays $v_x,v_y,v_z$ of shape $(n,K)$.)

:::answer Full solution with line-by-line explanation
```python
import numpy as np
from mlip import graphene, rattle, GrapheneToy, neighbors, Tensor, grad, Adam, rmse, random_rotation

pot, rc = GrapheneToy(), 3.2
make = lambda k: rattle(graphene(2.46 * (1 + 0.02 * np.sin(k)), 2), 0.06, seed=k)
def batch(S):
    I, J, D, off = [], [], [], 0
    for s in S:
        i, j, d, _ = neighbors(s, rc); I.append(i + off); J.append(j + off); D.append(d); off += len(s)
    E = np.array([pot.energy(s) for s in S]); F = np.vstack([pot.compute(s)[1] for s in S])
    return np.concatenate(I), np.concatenate(J), np.vstack(D), E, F, np.repeat(np.arange(len(S)), len(S[0]))

K, NR, T = 12, 8, 2; rng = np.random.default_rng(0); rn = lambda *s: rng.standard_normal(s)
mu = np.linspace(1.1, rc, NR); gam = 1 / (mu[1] - mu[0]) ** 2; e0 = pot.energy(graphene()) / 2
P = {"emb": Tensor(rn(1, K) * 0.5), "out": Tensor(rn(K, 1) * 0.3), "e": Tensor(np.zeros((1, 1)))}
for t in range(T):
    for nm in ("Ws", "Wvs", "Wvv"): P[f"{nm}{t}"] = Tensor(rn(NR, K) * 0.6)
    for nm in ("A", "U", "V", "B", "C", "G"): P[f"{nm}{t}"] = Tensor(rn(K, K) / np.sqrt(K))
    P[f"b{t}"] = Tensor(np.zeros((1, K)))
names = list(P)

def energy(P, i, j, D, n):
    r = ((D * D).sum(1, True)) ** 0.5; u = D * r ** -1.0
    rbf = (-gam * (r - mu) ** 2.0).exp() * (0.5 * ((np.pi / rc * r).cos() + 1.0))
    s = P["emb"] * np.ones((n, 1)); v = [Tensor(np.zeros((n, K)))] * 3
    ex = np.eye(3)[:, :, None]                                                     # picks x, y, z components of u
    for t in range(T):
        sj = s.take(j); fs, fvs, fvv = (sj * (rbf @ P[f"{w}{t}"]) for w in ("Ws", "Wvs", "Wvv"))
        ds = fs.index_add(i, n)                                                    # scalar message
        v = [v[c] + (fvs * (u @ ex[c]) + v[c].take(j) * fvv).index_add(i, n) * 0.3 for c in range(3)]      # vector message
        s = s + (ds @ P[f"A{t}"] + P[f"b{t}"]).silu()
        Uv, Vv = [x @ P[f"U{t}"] for x in v], [x @ P[f"V{t}"] for x in v]
        dot = Uv[0] * Vv[0] + Uv[1] * Vv[1] + Uv[2] * Vv[2]                        # angles enter here
        s = s + (dot @ P[f"B{t}"]).tanh() + dot @ P[f"C{t}"] * 0.1
        g = (s @ P[f"G{t}"]).tanh(); v = [x + g * y for x, y in zip(v, Uv)]        # gated update of vectors
    return s @ P["out"] + P["e"]

def model(P, i, j, D, ns, sid, n):
    D = Tensor(D); e = energy(P, i, j, D, n)
    E = e.reshape(n).index_add(sid, ns) + e0 * n / ns
    (g,) = grad(E.sum(), [D]); return E, g.index_add(i, n) - g.index_add(j, n)

def loss(P, data):
    i, j, D, E, F, sid = data; ns, n = len(E), len(F); e, f = model(P, i, j, D, ns, sid, n)
    return 20.0 * (((e - E) * (ns / n)) ** 2.0).sum() * (1 / ns) + ((f - F) ** 2.0).sum() * (1 / (3 * n))

train = [batch([make(8 * b + k) for k in range(8)]) for b in range(5)]; test = batch([make(9000 + k) for k in range(12)])
R = random_rotation(1); i, j, D, _, F, sid = test
(ea, fa), (eb, fb) = model(P, i, j, D, 12, sid, len(F)), model(P, i, j, D @ R.T, 12, sid, len(F))
print(f"untrained network: |E(R) - E| = {np.abs(ea.data - eb.data).max():.1e},  |F(R) - R F| = {np.abs(fb.data - fa.data @ R.T).max():.1e}")
plist = [P[k] for k in names]; opt = Adam(plist, 0.01); steps = 800
for it in range(steps):
    L = loss(P, train[it % 5]); opt.step(grad(L, plist), lr=0.01 * 0.5 * (1 + np.cos(np.pi * it / steps)) + 1e-4)
    if it in (0, 100, 300, steps - 1):
        e, f = model(P, i, j, D, 12, sid, len(F)); dF = f.data - F
        print(f"step {it + 1:4d}  loss {float(L.data):9.4f}   test: {1000 * rmse(e.data / 8, test[3] / 8):7.1f} meV/atom   in-plane {1000 * rmse(dF[:, :2], 0):6.0f}   out-of-plane {1000 * rmse(dF[:, 2], 0):6.0f} meV/A")
print(f"spread of forces: in-plane {1000 * F[:, :2].std():.0f}, out-of-plane {1000 * F[:, 2].std():.0f} meV/A;  parameters: {sum(p.data.size for p in plist)}")
```

**Equivariance test.** Before training, rotating all edge vectors changes the energy by round-off and rotates the forces. An error of 1e-3 here would indicate a bug.

**Vectors as three arrays.** `x @ U` mixes channels for each Cartesian component separately with the *same* matrix, exactly what Schur's lemma allows.

**Result.** With the same data and number of steps, the errors are about half of those of Module 10: 0.19 instead of 0.37 eV/Å in the plane, 0.18 instead of 0.42 eV/Å out of the plane, and 5 instead of 8 meV/atom. The comparison is not perfectly fair, since this network has about four times more parameters; increase `K` in Module 10 and see how much of the gap remains. A step also costs about four times more: accuracy per structure and accuracy per second are different questions.
:::

## 12.5 Using NequIP and Allegro

```yaml
# config.yaml (NequIP framework, abbreviated; keys follow the 0.7+ Hydra layout, check the documentation of your version)
run: [train, test]
cutoff_radius: 6.0
model_type_names: [Mo, S]
data:
  _target_: nequip.data.datamodule.ASEDataModule
  split_dataset: {file_path: mos2.extxyz, train: 0.8, val: 0.1, test: 0.1}
training_module:
  _target_: nequip.train.EMALightningModule
  model: {_target_: nequip.model.NequIPGNNModel, l_max: 2, num_layers: 4, num_features: 64, parity: true, r_max: 6.0}
```

```bash
nequip-train -cn config.yaml
nequip-compile best.ckpt mos2.nequip.pt2 --mode aotinductor --device cuda --target ase
```

## Applicability in 2D and 3D

| | 3D | 2D |
|---|---|---|
| NequIP / SevenNet | Molecules, ionic conductors, alloys, amorphous solids; universal versions | Excellent data efficiency (100–300 structures for one monolayer); use $l_{max}\ge2$ and $r_c\ge6$ Å |
| Allegro | Millions of atoms: grain boundaries, biomolecules | Moiré superlattices and polycrystals; strict locality means the cutoff must span the layers |
| PaiNN | Molecules, catalysis | Good for adsorbates on sheets |

:::quiz single
You need 200 000 atoms of twisted bilayer MoS₂ on 8 GPUs. Which design fits best?
- [ ] sGDML
- [x] A strictly local model (Allegro, ACE, NEP or DeePMD) with a cutoff large enough to include the next layer
- [ ] A GAP with 9000 representative environments on CPUs
- [ ] A message-passing network with 10 layers
> Strict locality gives cheap domain decomposition. The cutoff must reach across the 6.2 Å layer spacing (the closest S–S distance between layers is about 3.5 Å), with extra long-range dispersion if needed.
:::

## Review quiz

:::quiz single
In PaiNN, angular information enters scalars through
- [ ] dihedral inputs
- [ ] the cutoff
- [ ] explicit angles
- [x] dot products of vector features
> ⟨v,v⟩ = Σ a_j a_k cos θ.
:::

:::quiz single
In NequIP, message sums are divided by a constant based on the average number of neighbours in order to
- [ ] enforce parity
- [ ] conserve energy
- [ ] reduce the cutoff
- [x] keep activations of order one
> Sums of n random terms grow as √n.
:::

:::quiz multi
Allegro's pair features
- [x] are attached to ordered pairs ij
- [x] carry equivariant components
- [ ] propagate between different centres
- [x] depend only on neighbours of i
> No propagation between centres keeps the model strictly local.
:::

:::quiz single
SevenNet solves the parallelisation problem of message passing by
- [x] exchanging node features and their gradients between processes after each layer
- [ ] removing message passing
- [ ] reducing the cutoff to 3 Å
- [ ] using one GPU only
> The ghost region stays at one cutoff.
:::

:::quiz single
Which path is forbidden for output 1o?
- [ ] $0e\otimes1o$
- [ ] $1o\otimes0e$
- [x] $1o\otimes1o$
- [ ] $1o\otimes2e$
> odd × odd = even parity.
:::

## Challenge questions

1. **Allowed paths.** A NequIP layer has input types $0e,1o$ and spherical harmonics up to $l_2 = 2$. Which ways are there to make a $1o$ output?

:::answer Answer
$0e\otimes1o\to1o$ (from $Y_1$); $1o\otimes0e\to1o$ (from $Y_0$); $1o\otimes2e\to1o$ (from $Y_2$). The product $1o\otimes1o\to1$ has even parity ($1e$) and is not allowed in $1o$. There are three paths, each with its own radial function.
:::

2. **Data efficiency.** Why might an equivariant model learn faster *per structure* although an invariant one can also represent the same energy?

:::answer Answer
The hypothesis class is better matched to the target. In an equivariant network, the angular dependence with low $l$ is present from the start and needs only a few radial functions, so fewer directions in function space must be determined by data. An invariant network must build the same dependence from sums of nonlinear functions of distances. In learning-curve terms the relevant functions have larger prior weight, which gives lower error for the same number of labels.
:::

**Read next.** Batzner et al., *Nature Commun.* 13, 2453 (2022). Schütt, Unke and Gastegger, ICML 2021. Musaelian et al., *Nature Commun.* 14, 579 (2023). Park et al., *J. Chem. Theory Comput.* 20, 4857 (2024). Simeon and De Fabritiis, "TensorNet", NeurIPS 2023.
