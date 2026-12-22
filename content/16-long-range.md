---
title: "Long-Range Interactions: Electrostatics and Dispersion"
part: Part IV · Beyond Short-Range Energies
focus: ★★★ Essential
time: 7 h
summary: What a cutoff throws away and how to put it back. Ewald summation derived for bulk and for layers, charge equilibration and fourth-generation networks, latent Ewald summation, dispersion between sheets with the 1/z⁴ law, and why LO-TO splitting is different in two dimensions.
---

All models so far are blind beyond the receptive field. For metals and covalent solids this is acceptable. For ionic crystals, polar layers, interfaces, electrolytes and stacked van der Waals materials it is a qualitative error.

## 16.1 What locality misses

Two neutral fragments at distance $R$ beyond the cutoff have zero interaction in a local model. The exact interaction decays as $R^{-1}$ (charges), $R^{-3}$ (dipoles) or $R^{-6}$ (dispersion). In a homogeneous bulk phase the effect of distant charges is screened and largely averages out, which a local model absorbs. It fails when screening is incomplete or symmetry is broken: surfaces, slabs with a net dipole (Janus layers), charged defects, and long-wavelength polar phonons.

## 16.2 Ewald summation

The energy $\frac12\sum_{i\neq j}q_iq_j/r_{ij}$ of a periodic crystal converges only conditionally (with $1/4\pi\epsilon_0 = 14.40$ eV Å absorbed in the units).

**Step 1.** Add and subtract Gaussian screening charges of width $\sigma$: $\frac1r = \frac{\mathrm{erfc}(r/\sqrt2\sigma)}r+\frac{\mathrm{erf}(r/\sqrt2\sigma)}r$. The first part is short-ranged; the second is smooth and is the potential of a Gaussian charge.

**Step 2.** Transform the smooth part. The Poisson equation $k^2\tilde\phi = 4\pi\tilde\rho$ with $\tilde\rho = e^{-\sigma^2k^2/2}$ gives $\frac{4\pi}{k^2}e^{-\sigma^2k^2/2}$. Summing over the lattice leaves reciprocal vectors only:

$$\boxed{\;E = \frac12\sum_{i,j,\mathbf n}{}^{'}q_iq_j\frac{\mathrm{erfc}(r_{ij\mathbf n}/\sqrt2\sigma)}{r_{ij\mathbf n}}+\frac{2\pi}V\sum_{\mathbf k\neq0}\frac{e^{-\sigma^2k^2/2}}{k^2}|S(\mathbf k)|^2-\frac{1}{\sqrt{2\pi}\,\sigma}\sum_iq_i^2\;},\quad S(\mathbf k) = \sum_iq_ie^{i\mathbf k\cdot\mathbf r_i}.$$

**Step 3.** The last term removes the interaction of each Gaussian with itself, contained in the reciprocal sum: $\frac12q^2\lim_{r\to0}\mathrm{erf}(r/\sqrt2\sigma)/r = \frac12q^2\frac{2}{\sqrt\pi}\frac1{\sqrt2\sigma} = \frac{q^2}{\sqrt{2\pi}\sigma}$. The $\mathbf k = 0$ term is dropped for neutral cells.

The result cannot depend on $\sigma$: the standard test of an implementation.

:::exercise The Madelung constant
Write `ewald(pos, q, cell, sigma, rc, kc)` in units where $E = \sum q_iq_j/r$, following the formula. Test: NaCl has $E = -1.747565/d$ per ion pair, with $d$ the nearest-neighbour distance.

```python starter
import numpy as np
from math import erfc

def ewald(pos, q, cell, sigma, rc, kc):
    return 0.0
```

```python solution
import numpy as np
from math import erfc

def ewald(pos, q, cell, sigma, rc, kc):
    V = abs(np.linalg.det(cell)); B = 2 * np.pi * np.linalg.inv(cell).T
    N = np.ceil(rc * np.linalg.norm(B, axis=1) / (2 * np.pi)).astype(int) + 1
    M = np.ceil(kc * np.linalg.norm(cell, axis=1) / (2 * np.pi)).astype(int)
    grid = lambda K: np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in K], indexing="ij"), -1).reshape(-1, 3)
    E = 0.0
    for T in grid(N) @ cell:
        r = np.linalg.norm(pos[None] - pos[:, None] + T, axis=2)
        m = (r > 1e-9) & (r < rc)
        qq = np.outer(q, q)[m]
        E += 0.5 * np.sum(qq * np.vectorize(erfc, otypes=[float])(r[m] / (np.sqrt(2) * sigma)) / r[m]) if m.any() else 0.0
    k = grid(M) @ B; k2 = (k ** 2).sum(1); ok = (k2 > 1e-9) & (k2 < kc ** 2); k, k2 = k[ok], k2[ok]
    S = np.exp(1j * k @ pos.T) @ q
    E += 2 * np.pi / V * np.sum(np.exp(-sigma ** 2 * k2 / 2) / k2 * np.abs(S) ** 2)
    return E - np.sum(q ** 2) / (np.sqrt(2 * np.pi) * sigma)
```

```python tests
import numpy as np
a = 2.0; f = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
pos = a * np.vstack([f, f + [.5, 0, 0]]); q = np.r_[np.ones(4), -np.ones(4)]
e1 = ewald(pos, q, a * np.eye(3), 0.35, 2.4, 20.0) / 4
e2 = ewald(pos, q, a * np.eye(3), 0.45, 3.0, 16.0) / 4
check_close(e1, -1.747565, "Madelung constant of NaCl (d = 1)", tol=1e-4)
check_close(e2, e1, "independent of the splitting width sigma", tol=1e-4)
```

**Line by line.** The rows of `B` are reciprocal lattice vectors. The real-space loop includes the image $T=0$ but excludes $r = 0$. `S` is the structure factor. Particle-mesh methods evaluate the same sum with FFTs in $O(N\log N)$.
:::

:::quiz single
What does the term $-\sum q_i^2/(\sqrt{2\pi}\sigma)$ do?
- [ ] It corrects for a charged cell
- [x] It removes the interaction of each Gaussian charge with itself, included in the reciprocal sum
- [ ] It adds the dispersion energy
- [ ] It makes the energy depend on σ
> |S(k)|² contains the terms i = j. Their real-space value is the self-energy of a Gaussian.
:::

### Layers: two-dimensional electrostatics

For periodicity only in the plane the Fourier transform of $1/r$ over $(x,y)$ is, for in-plane $\mathbf k$,

$$\int\frac{e^{-i\mathbf k\cdot\boldsymbol\rho}}{\sqrt{\rho^2+z^2}}\,d^2\rho = \frac{2\pi}ke^{-k|z|}.$$

Two facts follow. A neutral, corrugated sheet has a potential that decays **exponentially** outside, with decay length $1/k_{min} = a/2\pi$ times a lattice factor: non-polar layers do not see each other's charges beyond 2–3 Å. And the $k = 0$ term, which describes the **average dipole** perpendicular to the sheet, gives a constant potential step $\Delta\phi = 4\pi P$ that does *not* decay: Janus and ferroelectric layers (MoSSe, In₂Se₃, CuInP₂S₆) interact at any distance.

In a code with 3D periodicity, artificial repetition of dipoles creates a spurious field. Use a dipole correction, or the truncated Coulomb kernel

$$v(\mathbf k) = \frac{4\pi}{k^2}\big[1-e^{-k_\parallel L_z/2}\cos(k_zL_z/2)\big],$$

which makes the images exactly invisible to each other if the slab is thinner than $L_z/2$.

## 16.3 Where do the charges come from?

**Third generation**: fit charges $q_i$ from local environments to reference DFT charges (Hirshfeld, Bader), then Ewald. Local charges cannot describe charge transfer over long distances.

**Fourth generation (4G-HDNNP): charge equilibration.** Networks predict electronegativities $\chi_i$, and the charges minimise

$$E_{Q}(\mathbf q) = \sum_i\Big(\chi_iq_i+\frac12J_iq_i^2\Big)+E_{elec}(\mathbf q)\quad\text{subject to}\quad\sum_iq_i = Q .$$

With a Lagrange multiplier $\lambda$, stationarity gives a linear system:

$$\sum_jA_{ij}q_j+\chi_i+\lambda = 0,\quad\sum_iq_i = Q\;\Rightarrow\;\begin{pmatrix}A&\mathbf 1\\\mathbf 1^T&0\end{pmatrix}\begin{pmatrix}\mathbf q\\\lambda\end{pmatrix} = \begin{pmatrix}-\boldsymbol\chi\\Q\end{pmatrix},$$

$A_{ii} = J_i+\frac{1}{\gamma_{ii}}\sqrt{2/\pi}$ and $A_{ij} = \mathrm{erf}(r_{ij}/\sqrt2\gamma_{ij})/r_{ij}$ with Gaussian charges and $\gamma_{ij} = \sqrt{\sigma_i^2+\sigma_j^2}$. Every charge depends on all atoms: non-local charge transfer. **Forces** do not need $\partial\mathbf q/\partial\mathbf r$ for $E_Q$ itself, because $E_Q$ is stationary in $\mathbf q$ on the constraint surface. If $\mathbf q$ enters another network, the extra term is obtained from *one* additional linear solve (adjoint method).

```python
import numpy as np
from math import erf
def qeq(pos, chi, J, sig, Q=0.0):
    n = len(pos); A = np.zeros((n + 1, n + 1)); ke = 14.3996
    for i in range(n):
        for j in range(n):
            g = np.hypot(sig[i], sig[j]); r = np.linalg.norm(pos[i] - pos[j])
            A[i, j] = ke * (np.sqrt(2 / np.pi) / g if i == j else erf(r / (np.sqrt(2) * g)) / r) + (J[i] if i == j else 0)
    A[:n, n] = A[n, :n] = 1
    x = np.linalg.solve(A, np.r_[-np.array(chi), Q]); q = x[:n]
    return q, chi @ q + 0.5 * q @ A[:n, :n] @ q
chain = np.array([[2.0 * k, 0, 0] for k in range(6)])
for label, chi in (("all equal          ", [0, 0, 0, 0, 0, 0]), ("last atom changed  ", [0, 0, 0, 0, 0, 5.0])):
    q, E = qeq(chain, np.array(chi, float), [2.0] * 6, [1.0] * 6)
    print(label, "charges:", np.round(q, 3) + 0.0, f" E = {E:.3f} eV")
print("changing one end alters the charge at the other end, 10 A away: no local model can do this")
```

**Latent Ewald summation (LES)** (Cheng and co-workers, 2025). Predict a *latent* charge from the local features, $q_i = Q_\phi(h_i)$, and add

$$E^{lr} = \frac1{2\epsilon_0V}\sum_{0<k<k_c}\frac{e^{-\sigma^2k^2/2}}{k^2}\Big|\sum_iq_ie^{i\mathbf k\cdot\mathbf r_i}\Big|^2 .$$

Everything is trained on energies and forces only; no DFT charges are needed. The charges come out close to physical ones and give Born charges $Z^*_{i,\alpha\beta} = \sqrt{\epsilon_\infty}\,\partial P_\alpha/\partial r_{i\beta}$, hence infrared spectra. LES can be added to MACE, NequIP, Allegro, CACE and CHGNet.

Others: PhysNet and SpookyNet (local charges, non-local attention), LODE (long-distance equivariant descriptors), Ewald message passing, AIMNet2, MACE-POLAR-1 (molecules), qNEP.

:::quiz multi
Which approaches can describe non-local charge transfer, where a change at one end of a molecule alters charges at the far end?
- [ ] Charges predicted from environments within 5 Å
- [x] Global charge equilibration (4G-HDNNP)
- [ ] A larger training set for a local model
- [x] A model with global attention or self-consistent charges
> LES with purely local latent charges gives long-range *interactions*, but each charge still depends only on its receptive field.
:::

## 16.4 Dispersion

Second-order perturbation theory for two fluctuating dipoles gives $-C_6/r^6$ (Casimir–Polder: $C_6 = \frac3\pi\int_0^\infty\alpha_A(i\omega)\alpha_B(i\omega)d\omega$). DFT-D3 adds

$$E_{disp} = -\frac12\sum_{i\neq j}\Big[s_6\frac{C_6^{ij}}{r^6+f(R_0)^6}+s_8\frac{C_8^{ij}}{r^8+f(R_0)^8}\Big]$$

with environment-dependent $C_6$.

**Between two sheets.** Sum $-C_6/r^6$ over a plane with density $n$ (per area) at height $z$:

$$\varepsilon(z) = -C_6n\int_0^\infty\frac{2\pi\rho\,d\rho}{(\rho^2+z^2)^3} = -\frac{\pi C_6n}{2z^4}.$$

So the energy per area decays as $z^{-4}$, much slower than between atoms. The fraction beyond a cutoff $r_c$ comes from atoms with $\rho^2+z^2>r_c^2$: $\int_{r_c^2-z^2}^\infty\frac{\pi\,du}{(u+z^2)^3} = \frac{\pi}{2r_c^4}$. Hence

$$\boxed{\;\frac{\text{dispersion lost by the cutoff}}{\text{total}} = \Big(\frac z{r_c}\Big)^4\;}$$

For graphite, $z = 3.35$ Å: 20 % lost at $r_c = 5$ Å, 10 % at 6 Å, 1.2 % at 10 Å. A flat constant loss would not matter, but it changes the interlayer distance and the force.

:::widget dispersion
:::

:::exercise Dispersion between layers
Write `lost_fraction(z, rc)` from a **numerical** sum over a honeycomb sheet and compare with $(z/r_c)^4$: put a probe atom at height $z$ above a hexagon centre and sum $r^{-6}$ over atoms out to a large radius.

```python starter
import numpy as np

def lost_fraction(z, rc, R=60.0, a=2.46):
    return 0.0
```

```python solution
import numpy as np

def lost_fraction(z, rc, R=60.0, a=2.46):
    N = int(R / a) + 3
    m, n = np.meshgrid(np.arange(-2 * N, 2 * N + 1), np.arange(-2 * N, 2 * N + 1))
    x = a * (m + n / 2).ravel(); y = a * np.sqrt(3) / 2 * n.ravel()
    d = a / np.sqrt(3)
    X = np.r_[x, x + a / 2]; Y = np.r_[y + d, y + d / 2]            # both sublattices, origin at a hexagon centre
    r2 = X ** 2 + Y ** 2 + z ** 2
    e = np.where(r2 < R ** 2 + z ** 2, r2 ** -3.0, 0.0)
    return e[r2 > rc ** 2].sum() / e.sum()
```

```python tests
check(abs(lost_fraction(3.35, 7.0) - (3.35 / 7) ** 4) < 0.01, "about 5-6 % is lost with a 7 A cutoff")
check(abs(lost_fraction(3.35, 10.0) - (3.35 / 10) ** 4) < 0.003, "about 1.3 % with 10 A")
check(lost_fraction(3.35, 5.0) > lost_fraction(3.35, 6.0) > 0.05, "the loss decreases with the cutoff")
```

**Line by line.** The honeycomb has two atoms per lattice point at $(0,d)$ and $(a/2,d/2)$ from a hexagon centre. The continuum formula works because the sheet is dense compared with $z$; at small cutoffs the result jumps when a shell of atoms enters: the sum gives 28 % at 5 Å, where the continuum formula says 20 %.
:::

**In practice**: train the MLIP on *dispersion-free* DFT and add D3 (or D4, MBD) analytically during MD. The learned part stays short-ranged and smooth. Or train on dispersion-inclusive energies with a large cutoff, 10 Å or more, for interlayer terms only.

## 16.5 Polar phonons: LO–TO splitting in 3D and 2D

A longitudinal optical phonon creates a polarisation $\mathbf P\parallel\mathbf q$ and a charge $\rho = -i\mathbf q\cdot\mathbf P$. In **3D** the field energy is $\propto\frac{4\pi}{q^2}|\mathbf q\cdot\mathbf P|^2/\epsilon_\infty$, independent of $|q|$: the dynamical matrix is *non-analytic* at $\Gamma$ and

$$\omega_{LO}^2-\omega_{TO}^2 = \frac{4\pi}{V\epsilon_\infty}\frac{Z^{*2}}\mu\quad\text{at }q\to0.$$

In **2D** the Coulomb kernel is $2\pi/q$, screened as $\epsilon(q) = \epsilon_{ext}+r_{eff}q$:

$$\omega_{LO}^2 = \omega_{TO}^2+\frac{\mathcal S\,q}{\epsilon_{ext}+r_{eff}q},$$

which **vanishes** at $\Gamma$ and rises linearly (Sohier et al., 2017). A short-range MLIP gives $\omega_{LO} = \omega_{TO}$ at $\Gamma$ in 3D: wrong for NaCl or GaN, unless the non-analytic term is added with Born charges. In 2D (h-BN, MoS₂) the value at $\Gamma$ is right, but the slope is missing.

:::widget loto
:::

## Applicability in 2D and 3D

| Situation | Short-range model sufficient? |
|---|---|
| Bulk metals, Si, diamond | Yes |
| Bulk ionic crystal, energies and MD | Often yes; not for LO phonons and charged defects |
| Isolated non-polar monolayer (graphene, MoS₂) | Yes, except the slope of the LO branch |
| Multilayers, exfoliation, sliding | Add dispersion |
| Janus or ferroelectric layers, gated layers | No: dipoles and external fields must be explicit |
| Electrolyte on a sheet | No |

:::quiz single
A short-range MLIP is trained on bulk GaN. Which phonon feature must be wrong?
- [ ] The acoustic velocities
- [x] The splitting between LO and TO at Γ
- [ ] The number of branches
- [ ] The TO frequency
> The splitting is caused by a macroscopic electric field, a non-analytic long-range term. Add the correction with Born charges and ε∞, as in phonopy.
:::

## Review quiz

:::quiz single
The dispersion energy between two parallel sheets decays as
- [x] $z^{-4}$
- [ ] $z^{-6}$
- [ ] $z^{-1}$
- [ ] $e^{-z}$
> Integrating r⁻⁶ over a plane.
:::

:::quiz single
Outside a neutral non-polar crystalline sheet the electrostatic potential decays
- [ ] as 1/z
- [ ] not at all
- [x] exponentially
- [ ] as 1/z³
> Each in-plane Fourier component decays as e^{−kz}.
:::

:::quiz multi
Charge equilibration
- [x] conserves the total charge through a Lagrange multiplier
- [x] makes every charge depend on all atoms
- [ ] needs no electronegativities
- [x] gives a linear system for the charges
> χ_i are predicted by the network.
:::

:::quiz single
In LES the latent charges are trained on
- [ ] infrared spectra
- [x] energies and forces only
- [ ] Born charges
- [ ] Bader charges
> Physical charges emerge from the fit.
:::

:::quiz single
LO–TO splitting at Γ in a monolayer is
- [ ] larger than in bulk
- [x] zero, with a finite slope
- [ ] infinite
- [ ] independent of screening
> ω_LO² − ω_TO² ∝ q/(ε + r_eff q).
:::

## Challenge questions

1. **Why does the splitting vanish in 2D?**

:::answer Answer
Field lines of a charge wave on a sheet escape into the vacuum. The potential is $2\pi\rho/q$, and with $\rho\sim qP$ the field energy is $\sim\rho^2\cdot2\pi/q\sim q$, which goes to zero for long wavelengths. In 3D the kernel $4\pi/q^2$ cancels the $q^2$ exactly.
:::

2. **Stationarity and forces.** Show that $dE_Q/d\mathbf r = \partial E_Q/\partial\mathbf r|_{\mathbf q}$.

:::answer Answer
$\frac{dE}{d\mathbf r} = \frac{\partial E}{\partial\mathbf r}+\sum_i\frac{\partial E}{\partial q_i}\frac{dq_i}{d\mathbf r}$. At the solution, $\partial E/\partial q_i = -\lambda$ for all $i$, so the second term is $-\lambda\frac{d}{d\mathbf r}\sum_iq_i = 0$ since the total charge is fixed. This is the Hellmann–Feynman argument again.
:::

**Read next.** Ko et al., *Nature Commun.* 12, 398 (2021). Cheng, "Latent Ewald summation", *npj Comput. Mater.* 11, 80 (2025); Kim et al., *J. Chem. Theory Comput.* (2025), arXiv:2507.14302. Grimme et al., *J. Chem. Phys.* 132, 154104 (2010). Sohier et al., *Nano Lett.* 17, 3758 (2017). Sohier, Calandra and Mauri, *Phys. Rev. B* 96, 075448 (2017).
