---
title: "Monte Carlo, Free Energies and Phase Boundaries"
part: Part VI · Rare Events, Free Energies and Quantum Nuclei
focus: ★★ Useful
time: 7 h
summary: Sampling without dynamics. The Metropolis rule from detailed balance, moves for volume and composition, free energies by thermodynamic integration, perturbation and Bennett's method, correcting a learned potential to DFT accuracy, and phase boundaries. Project - the solid–solid transition of a model crystal.
---

A potential that gives perfect forces still doesn't tell you which phase is stable at 600 K. That is decided by the free energy, an integral over all configurations. This module computes it, and shows how the small errors of a learned potential can be removed afterwards.

## 23.1 The Metropolis algorithm

We want configurations with probability $\pi(\mathbf R)\propto e^{-\beta E(\mathbf R)}$, $\beta = 1/k_BT$. A random walk with transition probabilities $W(o\to n)$ keeps $\pi$ stationary if **detailed balance** holds,

$$\pi(o)\,W(o\to n) = \pi(n)\,W(n\to o).$$

Write $W$ as proposal times acceptance. With symmetric proposals, the choice

$$\boxed{A(o\to n) = \min\left[1, e^{-\beta(E_n-E_o)}\right]}$$

satisfies it: if $E_n>E_o$ the left side is $\pi(o)e^{-\beta(E_n-E_o)} = \pi(n)$, and the reverse move is accepted with certainty. Only energy *differences* enter. The partition function is never needed, and neither are forces.

A move of one atom changes only the terms of its neighbourhood. With a local potential that costs one environment update instead of $N$. For message-passing models the changed region is larger, $L\,r_c$, and most of the advantage is lost; there, moves of all atoms along the force (hybrid Monte Carlo) pay better.

**Rejected moves count.** If a move is refused, the old configuration enters the average once more. Forgetting this is the classic error.

:::exercise Metropolis for one particle
Write `metropolis(E, x0, beta, step, n, seed)`: `n` steps for a particle in one dimension with energy function `E`, proposals $x+\text{step}\cdot u$ with $u$ uniform in $[-1, 1]$. Return the array of positions after every step and the acceptance ratio.

```python starter
import numpy as np

def metropolis(E, x0, beta, step, n, seed=0):
    return np.full(n, x0), 1.0
```

```python solution
import numpy as np

def metropolis(E, x0, beta, step, n, seed=0):
    rng = np.random.default_rng(seed)
    x, e, xs, acc = x0, E(x0), np.empty(n), 0
    for i in range(n):
        y = x + step * rng.uniform(-1, 1)
        ey = E(y)
        if ey <= e or rng.random() < np.exp(-beta * (ey - e)):
            x, e, acc = y, ey, acc + 1
        xs[i] = x
    return xs, acc / n
```

```python tests
import numpy as np
xs, a = metropolis(lambda x: 0.5 * 4.0 * x * x, 0.0, 2.0, 1.0, 60000)
check(abs(np.mean(xs ** 2) - 1 / 8) < 0.006, "<x^2> = 1/(beta k)")
check(0.3 < a < 0.8, "acceptance ratio is reasonable")
xs, a = metropolis(lambda x: 0.0 if 0 <= x <= 1 else np.inf, 0.5, 1.0, 0.7, 40000)
check(abs(xs.mean() - 0.5) < 0.02 and abs(np.mean(xs < 0.1) - 0.1) < 0.015, "flat box stays flat: rejected moves are counted")
```

**Line by line.** The energy of the current state is stored, so each step costs one evaluation. `xs[i] = x` runs whether or not the move was accepted. The box test catches the mistake of recording accepted moves only: the density near the walls would be too low.
:::

:::quiz single
Your acceptance ratio is 0.99. What does that suggest?
- [ ] Excellent sampling
- [x] The steps are too small, and successive configurations are almost identical
- [ ] The temperature is wrong
- [ ] Detailed balance is violated
> For single-atom moves aim at roughly 0.3 to 0.5. What matters is how fast the walk forgets its past.
:::

## 23.2 Volume and composition as variables

At constant pressure the volume fluctuates. Use scaled coordinates $\mathbf s = V^{-1/3}\mathbf r$; the change of variables contributes $V^N$, and a move $V_o\to V_n$ is accepted with

$$A = \min\left[1, \exp\{-\beta[E_n-E_o+P(V_n-V_o)]+N\ln(V_n/V_o)\}\right].$$

For an alloy, the slowest process in dynamics is the exchange of atoms: diffusion can take milliseconds. Monte Carlo doesn't care. Propose to **swap** two atoms of different kind, or, in the *semi-grand* ensemble, to change the kind of one atom at fixed difference of chemical potentials $\Delta\mu$:

$$A = \min\left[1, e^{-\beta(\Delta E-\Delta\mu)}\right]\quad\text{for A}\to\text{B}.$$

This is where learned potentials shine: one swap is one local update, and short-range order in a multi-component alloy comes out with DFT quality. Mix swaps with ordinary displacements or short MD runs, so that the lattice can relax around the new atoms.

```python
import numpy as np

rng = np.random.default_rng(1)
L, J = 16, -0.02                                  # square lattice alloy; J < 0: unlike neighbours attract
def run(kT, sweeps=250):
    s = rng.permutation(np.repeat([1, -1], L * L // 2)).reshape(L, L)
    nb = lambda i, j: s[(i + 1) % L, j] + s[i - 1, j] + s[i, (j + 1) % L] + s[i, j - 1]
    for _ in range(sweeps * L * L):
        i, j, k, l = rng.integers(0, L, 4)
        if s[i, j] == s[k, l]:
            continue
        def local():
            return -J * (s[i, j] * nb(i, j) + s[k, l] * nb(k, l))
        old = local(); s[i, j], s[k, l] = s[k, l], s[i, j]; new = local()
        if new > old and rng.random() >= np.exp(-(new - old) / kT):
            s[i, j], s[k, l] = s[k, l], s[i, j]
    return np.mean(s * np.roll(s, 1, 0))           # -1: perfect order, 0: random

for kT in (0.03, 0.10, 0.30):
    print(f"kT = {kT:.2f} eV   short-range order {run(kT):+.2f}")
```

:::quiz multi
Why is Monte Carlo often better than MD for alloys?
- [x] Swaps change the composition of sites without any barrier
- [x] No forces are needed for swaps
- [ ] It gives diffusion coefficients
- [ ] It works without a potential
> Monte Carlo has no clock. Diffusion needs dynamics or kinetic Monte Carlo (24.4).
:::

## 23.3 Free energies

$F = -k_BT\ln Z$ isn't an average, so no single run yields it. *Differences* are available. Let $E_\lambda = (1-\lambda)E_0+\lambda E_1$. Then $\partial F/\partial\lambda = \langle\partial E_\lambda/\partial\lambda\rangle_\lambda$, and

$$\boxed{F_1-F_0 = \int_0^1\langle E_1-E_0\rangle_\lambda\,d\lambda}$$

(**thermodynamic integration**). For a crystal, choose as $E_0$ an **Einstein crystal**, atoms bound to their sites by springs, whose free energy is known exactly.

**Perturbation.** One run may suffice: $F_1-F_0 = -k_BT\ln\langle e^{-\beta(E_1-E_0)}\rangle_0$. It fails when the two systems visit different places, because the average then depends on configurations that are never seen.

**Bennett's method** uses runs of both systems and weighs them optimally. The difference $\Delta F$ solves

$$\sum_{i\in0}\frac1{1+e^{\beta(\Delta_i-\Delta F)}} = \sum_{j\in1}\frac1{1+e^{-\beta(\Delta_j-\Delta F)}},\qquad \Delta = E_1-E_0\ \ (\text{equal numbers}).$$

:::exercise Bennett's acceptance ratio
Write `bar(d0, d1, beta)` that returns $F_1-F_0$ from samples `d0` of $E_1-E_0$ drawn in system 0 and `d1` of the same quantity drawn in system 1, with equal numbers of samples. Solve the equation by bisection.

```python starter
import numpy as np

def bar(d0, d1, beta):
    return 0.5 * (d0.mean() + d1.mean())
```

```python solution
import numpy as np

def bar(d0, d1, beta):
    def f(x):
        a = 1 / (1 + np.exp(np.clip(beta * (d0 - x), -500, 500)))
        b = 1 / (1 + np.exp(np.clip(-beta * (d1 - x), -500, 500)))
        return a.sum() - b.sum()                       # grows with x
    lo, hi = min(d0.min(), d1.min()) - 10 / beta, max(d0.max(), d1.max()) + 10 / beta
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)
```

```python tests
import numpy as np
rng = np.random.default_rng(0); beta, k0, k1, n = 2.0, 1.0, 9.0, 200000
x0, x1 = rng.normal(0, 1 / np.sqrt(beta * k0), n), rng.normal(0, 1 / np.sqrt(beta * k1), n)
d = lambda x: 0.5 * (k1 - k0) * x * x + 0.7
exact = 0.7 + np.log(k1 / k0) / (2 * beta)
check_close(bar(d(x0), d(x1), beta), exact, "two springs", tol=6e-3)
check_close(bar(np.full(10, 0.3), np.full(10, 0.3), beta), 0.3, "constant shift", tol=1e-9)
```

**Line by line.** Two harmonic systems have $F = -\frac1{2\beta}\ln(2\pi/\beta k)$, so the exact difference is $\ln(k_1/k_0)/2\beta$ plus the shift. The left sum grows with $x$ and the right one falls, so bisection can't miss the root. `np.clip` avoids overflow for very unlikely samples.
:::

:::quiz single
You estimate $F_1-F_0$ by perturbation from system 0 and get a different value from system 1. What is wrong?
- [ ] The free energy depends on the direction
- [x] The two systems overlap too little; use intermediate steps or Bennett's method
- [ ] The time step is too long
- [ ] Nothing, take the smaller value
> The two estimates err in opposite directions. Their distance is a useful warning.
:::

## 23.4 From the potential to DFT

A learned potential with 2 meV/atom error shifts a melting point by many kelvin. But its configurations are almost those of DFT. So take configurations from a long run with the potential, compute a few dozen of them with DFT, and correct:

$$F_{\rm DFT}-F_{\rm ML} = -k_BT\ln\langle e^{-\beta(E_{\rm DFT}-E_{\rm ML})}\rangle_{\rm ML}\approx\langle\Delta\rangle-\frac{\beta}2\,\mathrm{var}(\Delta).$$

The second form is the cumulant expansion, exact if $\Delta$ is Gaussian. Note what matters: the **mean** of the error shifts $F$, a constant shift equal in both phases cancels, and the *spread* must stay below about $k_BT$ for the whole cell. For $N$ atoms with independent errors $\sigma$ the spread grows as $\sqrt N\sigma$: with 2 meV and 100 atoms it is 20 meV, fine at room temperature.

```python
import numpy as np

rng = np.random.default_rng(2)
kT, n_atoms, sigma = 0.0259, 100, 0.002                       # 300 K, 2 meV per atom
spread = np.sqrt(n_atoms) * sigma
exact = 0.05 - spread ** 2 / (2 * kT)
for m in (10, 50, 500):
    est = [(lambda d: -kT * np.log(np.mean(np.exp(-d / kT))))(rng.normal(0.05, spread, m)) for _ in range(2000)]
    print(f"{m:4d} DFT runs: {np.mean(est)*1000:6.2f} ± {np.std(est)*1000:.2f} meV per cell   (exact {exact*1000:.2f})")
```

:::quiz multi
Which errors of a potential change the predicted transition temperature between two phases?
- [ ] A constant error per atom, the same in both phases
- [x] A mean error that differs between the phases
- [x] Wrong phonon frequencies in one phase
- [ ] Random noise that averages to zero in both, much smaller than $k_BT$
> Only the difference between the phases counts.
:::

## 23.5 Phase boundaries

Two phases coexist where their free energies per atom are equal at the same $T$ and $P$. Three ways lead there:

1. compute $G(T)$ of both and find the crossing;
2. simulate both together in one long cell, and see which one grows (**coexistence method**, the standard for melting);
3. follow a known point with the **Clausius–Clapeyron equation** $\dfrac{dP}{dT} = \dfrac{\Delta H}{T\,\Delta V}$, one short run of each phase per step.

Free energies cross at small angles. If the entropies differ by $\Delta S$, an error $\delta F$ moves the temperature by $\boxed{\delta T = \delta F/\Delta S}$. For melting, $\Delta S\approx1\,k_B$ per atom: 1 meV means 12 K. For two crystal structures $\Delta S$ is often $0.1\,k_B$, and the same error means 120 K. This is why solid–solid transitions are a hard test for any potential.

:::quiz single
Two crystal structures differ in entropy by $0.05\,k_B$ per atom. Your free energies are accurate to 0.5 meV per atom. How uncertain is the transition temperature?
- [ ] 1 K
- [ ] 6 K
- [x] About 120 K
- [ ] 1200 K
> $0.5\ \mathrm{meV}/(0.05\times0.0862\ \mathrm{meV/K}) = 116$ K.
:::

## Applicability in 2D and 3D

Everything carries over to layers, with two changes. The volume move becomes an **area** move, $N\ln(A_n/A_o)$, with the vacuum left alone. And long-wavelength bending contributes to the entropy of a free sheet, so compare free energies only for cells of equal size, or extrapolate. For a sheet on a substrate use the same substrate in both phases.

## Challenge questions

1. **Why is the free-energy curve concave in λ?** Show that $\partial^2F/\partial\lambda^2\le0$ for $E_\lambda = E_0+\lambda\Delta$, and use it to bound $\Delta F$.

:::answer Answer
Differentiating $\langle\Delta\rangle_\lambda$ gives $\partial^2F/\partial\lambda^2 = -\beta(\langle\Delta^2\rangle-\langle\Delta\rangle^2)\le0$. The slope $\langle\Delta\rangle_\lambda$ falls from $\lambda=0$ to 1, so $\langle\Delta\rangle_1\le\Delta F\le\langle\Delta\rangle_0$: the Gibbs–Bogoliubov inequality. Two short runs bracket the answer.
:::

2. **Why does the acceptance rule for volume moves contain $N\ln(V_n/V_o)$?**

:::answer Answer
In scaled coordinates $\int d^{3N}r = V^N\int d^{3N}s$. The weight of a state $(\mathbf s,V)$ is $V^Ne^{-\beta(E+PV)}$, and the ratio of the weights gives the logarithm. Without interactions the rule must reproduce $\langle V\rangle = (N+1)k_BT/P$, the ideal gas.
:::

## Plan your project: a solid–solid transition

**Brief.** A one-dimensional model crystal has two structures. A is lower in energy, B has softer springs and therefore more entropy. Find the temperature at which B becomes stable, by thermodynamic integration with Metropolis sampling, and compare with the exact harmonic result.

**Plan before you code.** What is $E_0$? Which quantity must be averaged? How many values of λ? How do you estimate the error?

:::answer Full solution with line-by-line explanation

```python
import numpy as np

kA, kB, eB, N = 6.0, 1.5, 0.060, 40                     # springs (eV/Å^2), energy of B above A (eV per atom)
KB = 8.617333e-5

def sample_mean(lam, T, rng, sweeps=1500):
    """<E_B - E_A> per atom in the mixed system, by Metropolis"""
    k, beta = (1 - lam) * kA + lam * kB, 1 / (KB * T)
    x, step, tot = np.zeros(N), 2.5 / np.sqrt(beta * k), 0.0
    for s in range(sweeps + 200):
        y = x + step * rng.uniform(-1, 1, N)            # atoms are independent: move all, judge each alone
        ok = rng.random(N) < np.exp(np.clip(-0.5 * beta * k * (y * y - x * x), -700, 0))
        x = np.where(ok, y, x)
        if s >= 200:
            tot += np.mean(0.5 * (kB - kA) * x * x) + eB
    return tot / sweeps

def delta_F(T, rng, n=8):
    g, w = np.polynomial.legendre.leggauss(n)           # Gauss points: few runs, high accuracy
    return 0.5 * sum(wi * sample_mean(0.5 * (gi + 1), T, rng) for gi, wi in zip(g, w))

exact = lambda T: eB + 0.5 * KB * T * np.log(kB / kA)
rng = np.random.default_rng(0)
Ts = np.array([600.0, 800.0, 1000.0, 1200.0, 1400.0])
dF = np.array([delta_F(T, rng) for T in Ts])
for T, f in zip(Ts, dF):
    print(f"T = {T:5.0f} K   F_B - F_A = {f*1000:6.2f} meV per atom   exact {exact(T)*1000:6.2f}")
a, b = np.polyfit(Ts, dF, 1)
print(f"transition at {-b/a:.0f} K, exact {2*eB/(KB*np.log(kA/kB)):.0f} K")
```

**Model.** Each atom sits in a harmonic well, so the exact answer is known: $F_B-F_A = \epsilon_B+\frac12k_BT\ln(k_B/k_A)$.

**Sampling.** The atoms don't interact, so all are moved in one array operation, and each is accepted or refused by itself. The step is chosen in units of the thermal width, which keeps the acceptance ratio about the same at every λ and T.

**Integration.** Eight Gauss–Legendre points integrate the smooth curve $\langle E_B-E_A\rangle_\lambda$ to far better than the statistical error. An equal spacing would need more runs.

**Result.** A straight line through $\Delta F(T)$ gives the entropy as its slope and the transition as its zero. Try changing `eB` by 1 meV and watch the temperature move by about 17 K.
:::

## The research frontier

- **Melting points from learned potentials** with DFT corrections, now routine for elements and moving to oxides and alloys.
- **Generative models** (normalising flows, diffusion) that propose whole configurations and are corrected by reweighting.
- **Free energies as training targets**: differentiating a phase diagram with respect to the parameters of the potential.

**Read next.** Bennett, *J. Comput. Phys.* 22, 245 (1976). Shirts and Chodera, *J. Chem. Phys.* 129, 124105 (2008). Jinnouchi, Karsai and Kresse, *Phys. Rev. B* 100, 014105 (2019). Noé et al., *Science* 365, eaaw1147 (2019).
