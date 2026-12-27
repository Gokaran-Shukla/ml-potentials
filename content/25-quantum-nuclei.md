---
title: "Quantum Nuclei: Path Integrals with Learned Potentials"
part: Part VI · Rare Events, Free Energies and Quantum Nuclei
focus: ★ Advanced
time: 6 h
summary: When nuclei are not classical. The size of the effect, the path-integral mapping onto ring polymers derived from Trotter's formula, energy estimators, normal modes and path-integral molecular dynamics, isotope effects and transport beyond the classical picture. Project - the heat capacity of a quantum crystal.
---

Newton's equations treat nuclei as points. For hydrogen at room temperature, and for carbon in graphene even at 1000 K, that isn't good enough. Path integrals fix it at the price of 10 to 100 copies of the system. With DFT that was heroic; with a learned potential it is an afternoon.

## 25.1 When does it matter?

Compare $\hbar\omega$ with $k_BT$. A classical oscillator has energy $k_BT$, a quantum one

$$\langle E\rangle = \hbar\omega\left(\tfrac12+\frac1{e^{\beta\hbar\omega}-1}\right) = \tfrac{\hbar\omega}2\coth\tfrac{\beta\hbar\omega}2 .$$

The mean square displacement is $\langle x^2\rangle = \langle E\rangle/m\omega^2$, so quantum nuclei spread *more*. An effective temperature makes this vivid: $k_BT^* = \langle E\rangle$.

```python
import numpy as np

KB = 8.617333e-5; h = 4.135667e-3                       # eV/K, eV/THz
print("mode                       THz    T* at 100 K   T* at 300 K")
for name, nu in (("O-H stretch in water", 105), ("graphene G mode", 47.4), ("silicon optical", 15.6), ("MoS2 A1g", 12.2), ("lead, acoustic", 1.5)):
    Ts = [0.5 * h * nu / np.tanh(0.5 * h * nu / (KB * T)) / KB for T in (100, 300)]
    print(f"{name:24s} {nu:6.1f} {Ts[0]:10.0f} K {Ts[1]:10.0f} K")
```

At 300 K the bond in water moves as if it had 2500 K. A potential for quantum simulations must therefore be trained on *much wider* distortions than the temperature suggests.

:::quiz single
You train a potential on 300 K classical MD of ice and use it for path-integral simulations. What do you expect?
- [ ] No problem, the temperature is the same
- [x] The potential will be asked about stretched bonds it has never seen
- [ ] The energy drifts because of the time step
- [ ] The heavy atoms become unstable
> Add frames from high-temperature runs or from path-integral runs themselves.
:::

## 25.2 The ring polymer

For one particle $\hat H = \hat T+\hat V$. The partition function is $Z = \mathrm{Tr}\,e^{-\beta\hat H}$. Split it into $P$ factors and use Trotter's formula, $e^{-\beta\hat H/P}\approx e^{-\beta\hat V/2P}e^{-\beta\hat T/P}e^{-\beta\hat V/2P}$. Between the factors insert complete sets of positions. The kinetic part gives Gaussians,

$$\langle x|e^{-\beta\hat T/P}|x'\rangle = \sqrt{\frac{mP}{2\pi\beta\hbar^2}}\,e^{-\frac{mP}{2\beta\hbar^2}(x-x')^2}.$$

Altogether

$$\boxed{Z_P\propto\int dx_1\cdots dx_P\,\exp\left\{-\beta\sum_{k=1}^P\left[\tfrac12m\omega_P^2(x_k-x_{k+1})^2+\tfrac1PV(x_k)\right]\right\},\quad\omega_P = \frac{\sqrt P}{\beta\hbar}}$$

with $x_{P+1} = x_1$. This is the partition function of a **classical ring** of $P$ beads joined by springs. Every classical sampling method works on it. For $P\to\infty$ it is exact (for distinguishable particles). $P = 1$ is classical mechanics. The error falls as $(\beta\hbar\omega_{max}/P)^2$, so choose $P$ a few times larger than $\beta\hbar\omega_{max}$: for water at 300 K about 32, for graphene at 300 K about 24.

For the harmonic oscillator, $Z_P$ can be evaluated for any $P$, a perfect test:

$$\langle x^2\rangle_P = \frac1{\beta m}\frac1P\sum_{k=0}^{P-1}\frac P{\,P\omega_k^2+\omega^2\,},\qquad\omega_k = 2\omega_P\sin\frac{\pi k}P .$$

:::exercise Convergence with the number of beads
Write `x2_beads(omega, beta, P)` for $m = \hbar = 1$, returning $\langle x^2\rangle_P$ by diagonalising the $P\times P$ matrix of the exponent: springs $\omega_P^2(x_k-x_{k+1})^2/2$ plus $\omega^2x_k^2/2P$. (The covariance matrix of a Gaussian $e^{-\beta x^TAx/2}$ is $A^{-1}/\beta$.)

```python starter
import numpy as np

def x2_beads(omega, beta, P):
    return 1 / (beta * omega ** 2)
```

```python solution
import numpy as np

def x2_beads(omega, beta, P):
    wP2 = P / beta ** 2
    S = np.roll(np.eye(P), 1, axis=0)
    A = wP2 * (2 * np.eye(P) - S - S.T) + omega ** 2 / P * np.eye(P)
    return np.trace(np.linalg.inv(A)) / (beta * P)
```

```python tests
import numpy as np
exact = lambda w, b: 0.5 / w / np.tanh(0.5 * b * w)
check_close(x2_beads(2.0, 3.0, 1), 1 / 12, "one bead is classical", tol=1e-12)
check(abs(x2_beads(2.0, 3.0, 64) / exact(2.0, 3.0) - 1) < 2e-3, "64 beads are quantum")
e = [abs(x2_beads(1.0, 8.0, P) - exact(1.0, 8.0)) for P in (32, 64)]
check(3.7 < e[0] / e[1] < 4.3, "error falls as 1/P^2")
```

**Line by line.** `S` shifts the ring by one bead, so $2I-S-S^T$ is the matrix of $\sum(x_k-x_{k+1})^2$. For $P = 1$ the shift is the identity and the springs vanish: the classical result remains. The trace averages over the beads, which are all equivalent.
:::

:::quiz multi
Which statements about the ring polymer are true?
- [x] The springs become stiffer as the temperature rises
- [x] A heavy particle has a small ring
- [ ] The beads show where the particle is at successive real times
- [x] Each bead feels the potential divided by P
> The position along the ring is *imaginary* time. The static averages are exact; the dynamics needs further approximations.
:::

## 25.3 Path-integral molecular dynamics

Give each bead a fictitious mass and run MD on the ring, with a thermostat. Two practical points:

**Normal modes.** The free ring has frequencies from 0 up to $2\omega_P$, so stiff springs would dictate a tiny step. In normal-mode coordinates the springs decouple and can be integrated *exactly*; the time step is then set by the physical forces alone.

**Energy.** Differentiating $\ln Z_P$ gives an estimator for the kinetic energy whose noise grows with $P$. The **centroid virial** estimator has none of that trouble:

$$\langle K\rangle = \frac{3Nk_BT}2+\frac1{2P}\sum_k\langle(\mathbf R_k-\bar{\mathbf R})\cdot\nabla V(\mathbf R_k)\rangle .$$

The forces on the beads are independent of each other: all $P$ copies go to the GPU as one batch. A learned potential therefore costs far less than $P$ times one run. Generalised Langevin thermostats ("PIGLET") reduce the number of beads to about six.

```python
import numpy as np

rng = np.random.default_rng(4)
def pimc(V, dV, beta, P, sweeps, d=0.5):                      # Monte Carlo on the ring, m = hbar = 1
    x = np.zeros(P); wP2 = P / beta ** 2; x2, K, n = 0.0, 0.0, 0
    even = np.arange(P) % 2 == 0
    for s in range(sweeps):
        for part in (even, ~even):                            # neighbours are never moved together
            y = x + part * d * rng.uniform(-1, 1, P)
            l, r = np.roll(x, 1), np.roll(x, -1)
            f = lambda q: 0.5 * wP2 * ((q - l) ** 2 + (q - r) ** 2) + V(q) / P
            ok = part & (rng.random(P) < np.exp(np.clip(-beta * (f(y) - f(x)), -700, 0)))
            x = np.where(ok, y, x)
        c = rng.uniform(-1.5, 1.5)                            # move the whole ring
        if rng.random() < np.exp(min(0, -beta * np.mean(V(x + c) - V(x)))):
            x = x + c
        if s > sweeps // 10:
            x2 += np.mean(x * x); K += 0.5 / beta + 0.5 * np.mean((x - x.mean()) * dV(x)); n += 1
    return x2 / n, K / n

V, dV = lambda x: 0.5 * x ** 2 + 0.25 * x ** 4, lambda x: x + x ** 3
xg = np.linspace(-6, 6, 1201); h = xg[1] - xg[0]              # exact answer from the Schrödinger equation
E, U = np.linalg.eigh(np.diag(1 / h ** 2 + V(xg)) - 0.5 / h ** 2 * (np.eye(1201, k=1) + np.eye(1201, k=-1)))
beta = 5.0; w = np.exp(-beta * (E - E[0])); w /= w.sum()
print("exact      <x^2> = %.3f" % (w @ (U.T ** 2 @ xg ** 2)))
for P in (1, 4, 16):
    print("P = %2d     <x^2> = %.3f   kinetic energy %.3f" % ((P,) + pimc(V, dV, beta, P, 30000)))
```

## 25.4 Dynamics, isotopes and transport

- **Isotopes.** Classical averages of structure and energy don't depend on the mass; quantum ones do. The free-energy change on replacing an isotope is $\int_{m_1}^{m_2}\langle K\rangle/m\,dm$ with a minus sign, and measured fractionation is a sharp test of a potential.
- **Real time.** Ring-polymer and centroid dynamics give approximate spectra and rates, including tunnelling through barriers above a crossover temperature $T_c = \hbar\omega^\ddagger/2\pi k_B$, where $\omega^\ddagger$ is the frequency of the unstable mode.
- **Heat transport.** Classical MD fills *all* modes equally, so the heat capacity is $3k_B$ per atom at any temperature. For graphene at 300 K the true value is about a third of that. Use a quantum treatment of the phonons (Boltzmann equation) at low temperature, classical Green–Kubo only well above the Debye temperature.

:::quiz single
Classical MD with a good potential gives a much too high heat capacity for diamond at 300 K. What should you improve?
- [ ] The potential
- [ ] The time step
- [x] The statistics of the nuclei: high-frequency modes are frozen in reality
- [ ] The cell size
> The Debye temperature of diamond is about 2200 K. No potential can repair classical statistics.
:::

## Applicability in 2D and 3D

Light, stiff sheets are strongly quantum: graphene and h-BN have in-plane modes near 45 THz. The zero-point motion expands the lattice by about 0.3 % and softens the elastic constants. The bending modes are the opposite, slow and classical down to low temperature. So in one and the same sheet, use quantum statistics for the plane and expect classical ripples. Hydrogen on graphene and water between layers need the full treatment.

## Challenge questions

1. **Why does the ring shrink to a point at high temperature?**

:::answer Answer
The spring constant is $m\omega_P^2 = mP/\beta^2\hbar^2$, which grows as $T^2$. The spread of a free ring is $\sqrt{\beta\hbar^2/12m}$ in each direction, the thermal wavelength up to a factor. When this is small compared with the scale on which $V$ changes, all beads feel the same potential, and the classical result follows.
:::

2. **Derive the classical limit of the centroid virial estimator, and check it for the harmonic oscillator at $T\to0$.**

:::answer Answer
For $\hbar\to0$ all beads coincide with the centroid and only $\frac12k_BT$ per degree of freedom remains. For the oscillator $\nabla V = m\omega^2x$, so $\langle K\rangle = \frac12k_BT+\frac12m\omega^2(\langle x^2\rangle-\langle\bar x^2\rangle)$. With $\langle\bar x^2\rangle = k_BT/m\omega^2$ this gives $\frac12m\omega^2\langle x^2\rangle$, which is $\hbar\omega/4$ at $T = 0$: half of the zero-point energy, as the virial theorem demands.
:::

## Plan your project: the heat capacity of a quantum crystal

**Brief.** Compute the heat capacity of a chain of atoms (nearest-neighbour springs, periodic) as a function of temperature with $P = 1$, 4, 16 and 64 beads, using normal modes, and compare with the exact quantum result.

**Plan before you code.** Which modes does the chain have? What is $Z_P$ for one mode? How do you get $C$ from $Z$?

:::answer Full solution with line-by-line explanation

```python
import numpy as np

N, wmax = 64, 1.0                                             # hbar = k_B = 1
w = wmax * np.abs(np.sin(np.pi * np.arange(1, N) / N))        # modes of the chain without the free translation

def lnZ(beta, P):
    """sum over the modes of the exact ln Z_P of a harmonic ring polymer"""
    k = np.arange(P)
    wk2 = 4 * P / beta ** 2 * np.sin(np.pi * k / P) ** 2      # squared ring frequencies
    lam = P * wk2[None, :] + w[:, None] ** 2                  # eigenvalues of P times the exponent matrix
    return -0.5 * np.sum(np.log(lam * beta ** 2 / P ** 2))

def heat_capacity(T, P, h=1e-3):
    b = 1 / T                                                 # C = beta^2 d^2 lnZ / d beta^2
    f = lambda s: lnZ(b * (1 + s), P)
    return (f(h) - 2 * f(0) + f(-h)) / h ** 2 / (N - 1)

def exact(T):
    x = w / T
    return np.mean(x ** 2 * np.exp(-x) / (1 - np.exp(-x)) ** 2)

print("  T     P=1    P=4    P=16   P=64   exact     (in units of k_B)")
for T in (0.05, 0.1, 0.2, 0.5, 1.0):
    print(f"{T:5.2f} " + " ".join(f"{heat_capacity(T, P):6.3f}" for P in (1, 4, 16, 64)) + f" {exact(T):7.3f}")
```

**Partition function.** For one mode, the Gaussian integral over the ring gives $Z_P = \prod_k(\beta^2\lambda_k/P^2)^{-1/2}$ up to constants. All factors of β are kept, since we differentiate with respect to it. In the limit of many beads the product becomes $1/2\sinh(\beta\omega/2)$.

**Derivative.** With $\beta' = \beta(1+s)$ the second derivative in $s$ at $s = 0$ is $\beta^2\partial_\beta^2\ln Z$, the heat capacity. For one bead, $\ln Z = -\ln\beta+\dots$ gives exactly 1 at every temperature: the law of Dulong and Petit, and the failure of classical MD.

**Reading the table.** Look at the lowest temperature. The columns approach the exact value only when $P$ exceeds $\omega_{max}/T$ by a good margin. With too few beads the result isn't between the classical and the quantum value: for P = 4 it even lies above Dulong and Petit. Nothing crashes and nothing warns you, so test the convergence yourself.
:::

## The research frontier

- **Quantum anharmonic crystals** such as high-pressure hydrides, where zero-point motion decides the structure.
- **Learned effective potentials** for centroids, which make quantum dynamics as cheap as classical MD.
- **Batched GPU engines** that run all beads of all replicas at once.

**Read next.** Tuckerman, *Statistical Mechanics*, on path integrals. Markland and Ceriotti, *Nat. Rev. Chem.* 2, 0109 (2018). Kapil et al., "i-PI 2.0", *Comput. Phys. Commun.* 236, 214 (2019). Althorpe, *Eur. Phys. J. B* 94, 155 (2021).
