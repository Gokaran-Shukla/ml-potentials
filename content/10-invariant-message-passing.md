---
title: "Message Passing I: SchNet, DimeNet, M3GNet, CHGNet"
part: Part III · Graph and Equivariant Networks
focus: ★★★ Essential
time: 7 h
summary: Atoms as a graph that learns its own descriptors. The message-passing equations, how body order and range grow with layers, SchNet's continuous filters, angles in DimeNet and GemNet, M3GNet, CHGNet and ALIGNN-FF, and what invariant messages cannot see. Project - train an invariant message-passing potential on energies and forces with automatic differentiation.
---

Descriptors are designed by hand; message-passing neural networks (MPNNs) learn them. Each atom carries a feature vector $h_i$ that is refined by exchanging messages with its neighbours.

## 10.1 The message-passing equations

The crystal is a graph: atoms are nodes, pairs with $r_{ij}<r_c$ are edges. Start from an element embedding $h_i^{(0)} = \mathbf e(Z_i)$, a learned vector, and for $t = 0,\dots,T-1$

$$\begin{aligned}
m_i^{(t)} &= \sum_{j\in\mathcal N(i)}M_t\big(h_i^{(t)},h_j^{(t)},\mathbf r_{ij}\big) &&\text{(message, sum over neighbours)}\\
h_i^{(t+1)} &= U_t\big(h_i^{(t)},m_i^{(t)}\big) &&\text{(update)}\\
E &= \sum_iR\big(h_i^{(T)}\big),\qquad\mathbf F = -\nabla E &&\text{(readout)}
\end{aligned}$$

Permutation invariance comes from the sums. If messages use only distances (and angles), all $h$ are rotation invariant.

**Element embeddings** solve the combinatorial problem of Module 04: features have a fixed length for any number of elements, and similar elements get similar vectors. This is what makes 89-element models possible.

### Receptive field

After one layer $h_i$ knows its neighbours within $r_c$; after $T$ layers it can depend on atoms up to $T\,r_c$ away, *if they are connected by a chain of edges*. With $r_c = 6$ Å and $T = 2$ the range is 12 Å.

**Proof by induction.** $h_i^{(t+1)}$ depends on $h_j^{(t)}$ for $r_{ij}<r_c$. If $h_j^{(t)}$ depends on atoms within $tr_c$ of $j$, then by the triangle inequality $h_i^{(t+1)}$ depends on atoms within $(t+1)r_c$ of $i$.

**Consequences.** (1) Better accuracy from semi-local information. (2) Parallel MD needs ghost atoms up to $Tr_c$, which is expensive: a cube of side $L$ needs a halo volume $(L+2Tr_c)^3-L^3$. (3) A layer separated by more than $r_c$ sends no message at all, regardless of $T$: two graphene sheets 7 Å apart do not interact in a 6 Å model.

:::widget receptive
:::

:::quiz single
A model has $r_c = 5$ Å and 4 layers. Two flat monolayers are 6 Å apart. Does the model see their interaction?
- [ ] Yes, because the receptive field is 20 Å
- [x] No, because no edge connects the layers
- [ ] Only if it is equivariant
- [ ] Yes, through periodic images
> Information travels along edges. The receptive field T·r_c is an upper bound that needs intermediate atoms.
:::

### Body order

If $M$ is linear in $h_j$, one layer gives sums over one neighbour (two-body) and the next multiplies this by another sum. Nonlinear updates mix all powers. After two layers with nonlinear functions, $h_i$ contains terms involving $i$, $j$, $k$ and formally all body orders, but only those reachable through *invariant* messages (section 10.4).

## 10.2 SchNet: continuous-filter convolutions

Convolutions on images use a table of weights on a grid; atoms are not on a grid. SchNet (Schütt et al., 2017) generates the weights with a network from the distance:

$$m_i = \sum_jh_j\circ W(r_{ij}),\qquad W(r) = \mathrm{MLP}\big(\{e^{-\gamma(r-\mu_k)^2}\}_k\big)f_c(r).$$

$\circ$ is the elementwise product: each feature channel has its own learned radial function. The energy uses shifted softplus activations to be smooth. In the language of Module 08, the first layer is $A_{i,k} = \sum_jW_k(r_{ij})e_k(Z_j)$: a $\nu = 1$, $l = 0$ atomic base with learned radial functions.

**PhysNet** adds attention masks, charges and dispersion. **CGCNN** and **MEGNet** are related networks for crystal properties without forces.

## 10.3 Adding angles: DimeNet, GemNet, M3GNet, ALIGNN, CHGNet

**DimeNet** places messages on *directed edges* $m_{ji}$ and lets them interact through the angle:

$$m_{ji}^{(t+1)} = f\Big(m_{ji}^{(t)},\sum_{k\in\mathcal N(j)\setminus i}f_{int}\big(m_{kj}^{(t)},e_{RBF}(r_{ji}),e_{SBF}(r_{kj},\alpha_{kji})\big)\Big).$$

The basis functions come from physics. Inside a sphere of radius $r_c$ with zero boundary value, the Schrödinger (Helmholtz) equation $-\nabla^2\psi = k^2\psi$ has solutions $j_l(z_{ln}r/r_c)Y_l^m$, with $z_{ln}$ the $n$-th root of the spherical Bessel function $j_l$. For $l = 0$, $j_0(x) = \sin x/x$ with roots $n\pi$, which gives, after normalisation $\int_0^{r_c}\psi^2r^2dr = 1$, the **radial Bessel basis** used today in almost every model:

$$\boxed{\;e_n(r) = \sqrt{\frac2{r_c}}\,\frac{\sin(n\pi r/r_c)}r\;}$$

Check: $\frac2{r_c}\int_0^{r_c}\sin^2(n\pi r/r_c)\,dr = 1$.

**GemNet** adds dihedral angles with two-hop interactions. **M3GNet** (Chen and Ong, 2022) uses three-body terms to update bonds, $\tilde e_{ij} = \sum_kj_l(z_{ln}r_{ik}/r_c)Y_l^0(\theta_{jik})\circ\sigma(Wh_k)f_c(r_{ij})f_c(r_{ik})$, and was the first broadly used universal potential (89 elements). **MatterSim** scales M3GNet up. **ALIGNN-FF** alternates between the atomistic graph and its line graph, whose nodes are bonds and whose edges are angles. **CHGNet** (Deng et al., 2023) is trained to predict magnetic moments from atomic features,

$$\mathcal L = \mathcal L_E+\mathcal L_F+\mathcal L_\sigma+w_m\sum_i\big||m_i|-|\hat m_i|\big| ,$$

so that features encode the charge state: Mn³⁺ and Mn⁴⁺ have different moments. It does *not* take spins as input, so it cannot compare ferromagnetic and antiferromagnetic order (Module 17).

:::quiz multi
Which statements about CHGNet are correct?
- [x] It predicts magnetic-moment magnitudes as an additional output
- [ ] It can give the energy difference between FM and AFM order of the same structure
- [x] Its energy depends only on positions, elements and cell
- [x] It is an invariant network using a bond graph with angles
> A single energy is returned for one geometry, so magnetic order cannot be selected. The moments act as a proxy for charge.
:::

## 10.4 What invariant message passing cannot see

Consider messages that use only distances. Each step refines $h_i$ from the multiset $\{(h_j,r_{ij})\}$: a geometric version of the Weisfeiler–Leman graph-colouring test. If two structures give the same colours at every step, no such network can separate them.

**Example**: a ring of six atoms, and two separate triangles with the same bond length, both with a cutoff between the first and second neighbour distances. Every atom has two neighbours at the same distance, so all $h_i$ agree in every layer, and the energies are predicted to be equal.

```python
import numpy as np
from mlip import System, neighbors, scatter
d0 = 1.4
hexagon = System(d0 * np.array([[np.cos(a), np.sin(a), 0] for a in np.arange(6) * np.pi / 3]))
tri = d0 / np.sqrt(3) * np.array([[np.cos(a), np.sin(a), 0] for a in np.arange(3) * 2 * np.pi / 3])
triangles = System(np.vstack([tri, tri + [10, 0, 0]]))
rng = np.random.default_rng(0); W = [rng.standard_normal((8, 8)) for _ in range(6)]; R = rng.standard_normal((5, 8))
def invariant_mpnn(s, layers=3, rc=2.0):
    i, j, D, r = neighbors(s, rc); h = np.ones((len(s), 8))
    rbf = np.sin(np.arange(1, 6) * np.pi * r[:, None] / rc) / r[:, None]
    for t in range(layers):
        h = np.tanh(h @ W[t] + scatter(i, h[j] * (rbf @ R), len(s)) @ W[t + 3])
    return h.sum()
def angle_term(s, rc=2.0):
    from mlip import triplets
    i, j, D, r = neighbors(s, rc); p, q = triplets(i, len(s)); u = D / r[:, None]
    return np.sum((u[p] * u[q]).sum(1))
for name, s in (("hexagon", hexagon), ("two triangles", triangles)):
    print(f"{name:14s} distance-only MPNN: {invariant_mpnn(s):.12f}    sum of cos(angle): {angle_term(s):+.3f}")
```

Angles (line graphs) or directional messages (Module 11) remove the degeneracy. A larger cutoff would too, but there is always another counterexample.

:::exercise One message-passing layer
Write `schnet_layer(h, i, j, w)`: features `h` (n, K), directed edges `i`, `j`, filters `w` (edges, K); return $h_i+\tanh(\sum_jh_j\circ w_{ij})$.

```python starter
import numpy as np

def schnet_layer(h, i, j, w):
    return h
```

```python solution
import numpy as np

def schnet_layer(h, i, j, w):
    m = np.zeros_like(h)
    np.add.at(m, i, h[j] * w)
    return h + np.tanh(m)
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
h = rng.standard_normal((4, 3)); i = np.array([0, 1, 1, 2, 2, 3]); j = np.array([1, 0, 2, 1, 3, 2]); w = rng.standard_normal((6, 3))
out = schnet_layer(h, i, j, w)
check_close(out[0], h[0] + np.tanh(h[1] * w[0]), "atom 0 receives one message from atom 1", tol=1e-12)
h2 = h.copy(); h2[3] += 1.0
o2 = schnet_layer(h2, i, j, w)
check(np.allclose(o2[0], out[0]) and not np.allclose(o2[2], out[2]), "one layer: atom 3 influences atom 2 but not atom 0")
o3 = schnet_layer(schnet_layer(schnet_layer(h2, i, j, w), i, j, w), i, j, w); o1 = schnet_layer(schnet_layer(out, i, j, w), i, j, w)
check(not np.allclose(o3[0], o1[0]), "three layers: atom 3 influences atom 0 through the chain")
```

**Line by line.** `h[j]` gathers sender features on each edge, multiplication by `w` filters them by distance, and `np.add.at` sums them at the receiver. The residual connection `h +` lets deep stacks train.
:::

## Plan your project: an invariant message-passing potential

Train a small network with two message-passing layers on energies and forces of the honeycomb monolayer `GrapheneToy`, a 2D test, using the course's autodiff engine.

**Plan before you code.** Forces need the derivative of $E$ with respect to edge vectors; the force loss then needs a second derivative. Which quantities are constant during training and can be precomputed?

:::answer Full solution with line-by-line explanation
```python
import numpy as np
from mlip import graphene, rattle, GrapheneToy, neighbors, Tensor, grad, Adam, fcut, rmse

pot, rc = GrapheneToy(), 3.2
make = lambda k: rattle(graphene(2.46 * (1 + 0.02 * np.sin(k)), 2), 0.06, seed=k)

def batch(S):
    """Join several structures into one disconnected graph."""
    I, J, D, off = [], [], [], 0
    for s in S:
        i, j, d, _ = neighbors(s, rc); I.append(i + off); J.append(j + off); D.append(d); off += len(s)
    E = np.array([pot.energy(s) for s in S]); F = np.vstack([pot.compute(s)[1] for s in S])
    return np.concatenate(I), np.concatenate(J), np.vstack(D), E, F, np.repeat(np.arange(len(S)), len(S[0]))

K, NR, T = 12, 8, 2; rng = np.random.default_rng(0)
P = [Tensor(rng.standard_normal((1, K)) * 0.5)]                                    # element embedding
for t in range(T):
    P += [Tensor(rng.standard_normal((NR, K)) * 0.6), Tensor(rng.standard_normal((K, K)) / np.sqrt(K)), Tensor(np.zeros((1, K)))]
P += [Tensor(rng.standard_normal((K, 1)) * 0.3), Tensor(np.zeros((1, 1)))]
mu = np.linspace(1.1, rc, NR); gam = 1 / (mu[1] - mu[0]) ** 2
e0 = pot.energy(graphene()) / 2

def model(P, i, j, D, ns, sid, n):
    D = Tensor(D); r = ((D * D).sum(1, True)) ** 0.5
    x = np.pi / rc; cut = 0.5 * ((x * r).cos() + 1.0)
    rbf = (-gam * (r - mu) ** 2.0).exp() * cut
    h = P[0] * np.ones((n, 1))
    for t in range(T):
        R, W, b = P[1 + 3 * t:4 + 3 * t]
        m = (h.take(j) * (rbf @ R)).index_add(i, n)                                # message: gather, filter, sum
        h = h + (m @ W + b).silu()                                                 # update
    e = h @ P[-2] + P[-1]
    E = e.reshape(n).index_add(sid, ns) + e0 * n / ns
    (g,) = grad(E.sum(), [D])                                                      # dE / dr_ij for all edges in one pass
    return E, g.index_add(i, n) - g.index_add(j, n)                                # Module 02: F_k = sum g_kj - sum g_ik

def loss(P, data):
    i, j, D, E, F, sid = data; ns, n = len(E), len(F)
    e, f = model(P, i, j, D, ns, sid, n)
    return 20.0 * (((e - E) * (ns / n)) ** 2.0).sum() * (1 / ns) + ((f - F) ** 2.0).sum() * (1 / (3 * n))

train = [batch([make(8 * b + k) for k in range(8)]) for b in range(5)]; test = batch([make(9000 + k) for k in range(12)])
opt = Adam(P, 0.01); steps = 800
for it in range(steps):
    L = loss(P, train[it % 5]); opt.step(grad(L, P), lr=0.01 * 0.5 * (1 + np.cos(np.pi * it / steps)) + 1e-4)
    if it in (0, 100, 300, steps - 1):
        e, f = model(P, test[0], test[1], test[2], 12, test[5], len(test[4])); dF = f.data - test[4]
        print(f"step {it + 1:4d}  loss {float(L.data):9.4f}   test: {1000 * rmse(e.data / 8, test[3] / 8):7.1f} meV/atom   in-plane {1000 * rmse(dF[:, :2], 0):6.0f}   out-of-plane {1000 * rmse(dF[:, 2], 0):6.0f} meV/A")
print(f"spread of forces: in-plane {1000 * test[4][:, :2].std():.0f}, out-of-plane {1000 * test[4][:, 2].std():.0f} meV/A;  parameters: {sum(p.data.size for p in P)}")
```

**Batching.** Several structures form one graph without edges between them: the same trick is used by every framework.

**Model.** `h.take(j) * (rbf @ R)` is SchNet's message. `grad(E.sum(), [D])` returns $\partial E/\partial\mathbf r_{ij}$ as a `Tensor` that remembers its history, so the loss on `f` can be differentiated with respect to the parameters: this is the double backward.

**Results.** The in-plane error ends near 0.37 eV/Å, 5 % of the in-plane spread, but the out-of-plane error is about 0.4 eV/Å, 20 % of its own spread, and it *rises* between steps 300 and 800 while the training loss still falls. The out-of-plane signal is small, the loss is dominated by in-plane forces, and a distance-only model sees out-of-plane motion only through second-order changes of distances. This is the central difficulty of 2D materials, met here in miniature.
:::

## Applicability in 2D and 3D

- **3D**: M3GNet, CHGNet, MatterSim and ALIGNN-FF cover most of the periodic table for screening, relaxation and MD of bulk inorganic crystals.
- **2D**: early models trained only on bulk crystals (MPtrj) underestimate restoring forces ("softening", Module 15), and often give imaginary ZA modes. Uni2D retrains the MatterSim architecture on about 20 000 monolayers. Fine-tune before use for phonons.
- **Interlayer**: choose a cutoff well above the interlayer distance; otherwise add a dispersion correction.

:::quiz single
Why do parallel MD codes prefer strictly local models over message-passing models?
- [ ] They have more parameters
- [x] The ghost region needed around each domain is $r_c$ instead of $T r_c$
- [ ] Message passing violates momentum conservation
- [ ] Local models need no neighbour lists
> With T = 3 and r_c = 6 Å the halo is 18 Å thick, often larger than the domain itself. Some codes communicate features between layers instead, which is efficient but needs special support.
:::

## Review quiz

:::quiz single
Element embeddings are useful because
- [ ] they make the model equivariant
- [ ] they contain the atomic mass
- [ ] they remove the cutoff
- [x] descriptor length does not grow with the number of elements
> They are learned vectors, one per element.
:::

:::quiz single
The basis $\sqrt{2/r_c}\sin(n\pi r/r_c)/r$ comes from
- [x] solutions of the Helmholtz equation in a sphere with l = 0
- [ ] Gaussian orbitals
- [ ] the Ewald sum
- [ ] Taylor expansion
> Zero boundary condition at r_c gives k = nπ/r_c.
:::

:::quiz multi
A distance-only message-passing network cannot distinguish a hexagon from two triangles. Remedies:
- [ ] Use more channels
- [x] Include bond angles
- [ ] Use more layers
- [x] Use directional (equivariant) messages
> More layers or channels do not add information that no message contains.
:::

:::quiz single
With $T$ layers and cutoff $r_c$, ghost atoms for domain decomposition are needed up to
- [x] $T r_c$
- [ ] $r_c$
- [ ] $r_c/T$
- [ ] $2^T r_c$
> Unless features are communicated between layers.
:::

:::quiz single
CHGNet's magnetic moments are
- [x] outputs that regularise the charge state
- [ ] always zero
- [ ] inputs chosen by the user
- [ ] used for spin dynamics
> They are trained labels, not degrees of freedom.
:::

## Challenge questions

1. **Halo cost.** A 40 Å cubic domain in bulk: compare the number of ghost atoms relative to real atoms for $r_c = 6$ Å with $T = 1$ and $T = 3$. Repeat for a 40 × 40 Å domain of a monolayer.

:::answer Answer
Bulk: $T = 1$: $(52/40)^3-1 = 1.20$; $T = 3$: $(76/40)^3-1 = 5.86$. Monolayer: $T = 1$: $(52/40)^2-1 = 0.69$; $T = 3$: $(76/40)^2-1 = 2.61$. The penalty of message passing is less severe in two dimensions.
:::

2. **Why Bessel functions?** Give two advantages of $\sin(n\pi r/r_c)/r$ over equally spaced Gaussians.

:::answer Answer
They are orthogonal on the sphere, so eight functions cover what needs 30–50 overlapping Gaussians. They vanish at $r_c$ and have a systematic resolution $\pi r_c/(n\pi) = r_c/n$ controlled by one integer. They also grow at small $r$, giving more resolution to the repulsive region.
:::

**Read next.** Gilmer et al., ICML 2017. Schütt et al., *J. Chem. Phys.* 148, 241722 (2018). Gasteiger et al., "DimeNet", ICLR 2020. Chen and Ong, *Nature Comput. Sci.* 2, 718 (2022). Deng et al., *Nature Mach. Intell.* 5, 1031 (2023). Choudhary et al., *Digital Discovery* 2, 346 (2023).
