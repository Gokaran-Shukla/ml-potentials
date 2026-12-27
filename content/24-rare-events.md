---
title: "Rare Events: Barriers, Paths and Kinetic Monte Carlo"
part: Part VI · Rare Events, Free Energies and Quantum Nuclei
focus: ★★ Useful
time: 7 h
summary: Processes that are too slow for molecular dynamics. Transition state theory derived, the nudged elastic band, umbrella sampling and metadynamics, kinetic Monte Carlo, and what a learned potential must know about saddle points. Project - vacancy diffusion from barrier to diffusion coefficient.
---

An atom next to a vacancy vibrates $10^{13}$ times a second and jumps perhaps once a millisecond. A direct simulation of one jump would need $10^{12}$ steps. The way out is to simulate the *rare* part cleverly and to calculate the waiting.

## 24.1 Transition state theory

Two valleys are separated by a ridge at $q = q^\ddagger$ along a coordinate $q$ with mass $m$. **Transition state theory** counts everything that crosses the ridge from left to right as a reaction. The rate is the flux through the dividing surface,

$$k = \frac{\langle\dot q\,\theta(\dot q)\,\delta(q-q^\ddagger)\rangle}{\langle\theta(q^\ddagger-q)\rangle} = \sqrt{\frac{k_BT}{2\pi m}}\;\frac{e^{-\beta F(q^\ddagger)}}{\int_{A}e^{-\beta F(q)}dq}.$$

For a harmonic valley and saddle this becomes **Vineyard's formula**

$$\boxed{k = \frac{\prod_{i=1}^{3N}\nu_i}{\prod_{i=1}^{3N-1}\nu_i^\ddagger}\;e^{-\Delta E/k_BT}}$$

with the frequencies of the minimum above and the *real* frequencies of the saddle below: one fewer, since one mode is unstable. The prefactor is typically $10^{12}$ to $10^{13}\ \mathrm{s^{-1}}$.

The theory overestimates the rate, because some trajectories turn back at once. The correction factor $\kappa\le1$ comes from short runs started on the ridge.

An error $\delta E$ in the barrier multiplies the rate by $e^{\delta E/k_BT}$. At 300 K, 60 meV is a factor of ten.

:::quiz single
A potential predicts a barrier of 0.70 eV; DFT gives 0.60 eV. By what factor is the rate at 300 K too small?
- [ ] 1.2
- [ ] 10
- [x] About 48
- [ ] About $10^4$
> $e^{0.10/0.02585} = 48$. Barriers must be checked separately, since no average test error shows this.
:::

:::exercise Rate from a one-dimensional profile
Write `tst_rate(F, m, kT, xl, xt)`: the exact transition-state rate for a free-energy function `F(x)` (accepts arrays), valley from `xl` to the ridge `xt`. Units: eV, Å, amu; return the rate in s⁻¹. Use a fine trapezoidal rule. Conversion: $1\ \mathrm{eV} = 9.64853\times10^{-3}\ \mathrm{amu\,Å^2/fs^2}$.

```python starter
import numpy as np

def tst_rate(F, m, kT, xl, xt):
    return 1e13
```

```python solution
import numpy as np

def tst_rate(F, m, kT, xl, xt):
    x = np.linspace(xl, xt, 20001)
    w = np.exp(-(F(x) - F(x).min()) / kT)
    Z = np.sum(0.5 * (w[1:] + w[:-1])) * (x[1] - x[0])
    v = np.sqrt(kT * 9.64853e-3 / (2 * np.pi * m))          # Å/fs
    return v * w[-1] / Z * 1e15
```

```python tests
import numpy as np
E, b, m = 0.5, 1.0, 28.0                                    # double well E (1 - (x/b)^2)^2, minima at +-b
F = lambda x: E * (1 - (x / b) ** 2) ** 2
nu = np.sqrt(8 * E / b ** 2 * 9.64853e-3 / m) / (2 * np.pi) * 1e15
r = tst_rate(F, m, 0.02585, -3.0, 0.0)
check(abs(r / (nu * np.exp(-E / 0.02585)) - 1) < 0.06, "agrees with the harmonic formula at low temperature")
r2 = tst_rate(F, 4 * m, 0.02585, -3.0, 0.0)
check_close(r2 / r, 0.5, "rate falls as 1/sqrt(m)", tol=1e-9)
```

**Line by line.** The weights are measured from the minimum, so `w[-1]` is the Boltzmann factor of the ridge. `v` is the average speed towards the right, $\langle\dot q\theta(\dot q)\rangle$. The product has the unit 1/fs, and $10^{15}$ turns it into 1/s. The test compares with $\nu e^{-\beta E}$, where $\nu$ follows from the curvature $8E/b^2$.
:::

## 24.2 The nudged elastic band

The saddle lies at the top of the lowest path between two minima. The **nudged elastic band** (NEB) places a chain of images between them and relaxes all at once. Two forces act on each image:

$$\mathbf F_i = \underbrace{\mathbf F^{true}_i-(\mathbf F^{true}_i\cdot\hat\tau_i)\hat\tau_i}_{\text{across the path}}+\underbrace{k\,(|\mathbf R_{i+1}-\mathbf R_i|-|\mathbf R_i-\mathbf R_{i-1}|)\,\hat\tau_i}_{\text{along the path}}.$$

The projection ("nudging") keeps the springs from cutting corners and the true force from pulling the images down. In the **climbing-image** version the highest image feels no spring, and its force along the path is *reversed*, so that it climbs exactly onto the saddle.

:::exercise A climbing-image NEB
Write `neb(grad, a, b, n, steps, dt, k)` for a function of two variables: `grad(p)` returns the gradient at a point. Use `n` images including the fixed ends `a` and `b`, start from the straight line, take the tangent from image $i-1$ to $i+1$ (normalised), and move by `dt` times the force. After half of the steps, let the highest image climb; `energy(p)` is given for finding it. Return the array of images.

```python starter
import numpy as np

def neb(energy, grad, a, b, n=11, steps=2000, dt=0.01, k=5.0):
    return np.linspace(a, b, n)
```

```python solution
import numpy as np

def neb(energy, grad, a, b, n=11, steps=2000, dt=0.01, k=5.0):
    R = np.linspace(np.asarray(a, float), np.asarray(b, float), n)
    for s in range(steps):
        top = 1 + int(np.argmax([energy(p) for p in R[1:-1]])) if s >= steps // 2 else -1
        F = np.zeros_like(R)
        for i in range(1, n - 1):
            t = R[i + 1] - R[i - 1]
            t /= np.linalg.norm(t)
            f = -np.asarray(grad(R[i]))
            along = f @ t
            if i == top:
                F[i] = f - 2 * along * t
            else:
                spring = k * (np.linalg.norm(R[i + 1] - R[i]) - np.linalg.norm(R[i] - R[i - 1]))
                F[i] = f - along * t + spring * t
        R += dt * F
    return R
```

```python tests
import numpy as np
E = lambda p: (1 - p[0] ** 2) ** 2 + 2 * (p[1] - 0.8 * (1 - p[0] ** 2)) ** 2      # curved valley, saddle at (0, 0.8), height 1
def g(p):
    x, y = p; u = y - 0.8 * (1 - x * x)
    return np.array([-4 * x * (1 - x * x) + 4 * u * 1.6 * x, 4 * u])
R = neb(E, g, (-1, 0), (1, 0), n=10)
top = R[np.argmax([E(p) for p in R])]
check(np.allclose(top, [0, 0.8], atol=2e-3), "the climbing image sits on the saddle")
check(abs(max(E(p) for p in R) - 1) < 1e-4, "barrier 1.0")
check(np.allclose(R[0], [-1, 0]) and np.allclose(R[-1], [1, 0]), "ends stay fixed")
```

**Line by line.** With ten images none lies exactly at the middle, so only climbing finds the top. For the climbing image, `f − 2(f·t)t` flips the part along the path. The spring force depends on the *difference* of two distances, so it only spaces the images evenly.
:::

:::quiz multi
Which statements about NEB are right?
- [x] The barrier without a climbing image is usually a little too low
- [x] A different starting path can lead to a different saddle
- [ ] The images follow a real trajectory in time
- [x] At the saddle exactly one mode must have an imaginary frequency
> Always finish with a vibrational calculation at the saddle.
:::

## 24.3 Free-energy barriers

At finite temperature, in liquids and at surfaces, one path isn't enough: the entropy of the ridge matters. Choose a **collective variable** $\xi(\mathbf R)$ and compute $F(\xi) = -k_BT\ln p(\xi)$. Direct sampling never sees the top, so help it.

**Umbrella sampling** adds a spring $\frac12\kappa(\xi-\xi_i)^2$ in a series of windows. The mean force in window $i$ is $F'(\bar\xi_i)\approx-\kappa(\bar\xi_i-\xi_i)$; integrating it gives the profile.

**Metadynamics** drops a small Gaussian hill at the current $\xi$ every few steps. The valleys fill up until the system moves freely, and minus the sum of the hills is the free energy. In the *well-tempered* version the hills become smaller with time, $w e^{-V(\xi)/k_B\Delta T}$, and the result converges.

```python
import numpy as np

rng = np.random.default_rng(3)
kT, dt = 0.1, 0.002                                       # double well with a barrier of 10 kT
dU = lambda x: 4 * x * (x * x - 1)
grid = np.linspace(-1.7, 1.7, 341); V = np.zeros(341); dV = np.zeros(341)
x, w, s, dT = -1.0, 0.02, 0.15, 0.9
crossings, side = 0, -1
for step in range(300000):
    i = int((x + 1.7) / 0.01)
    x += -(dU(x) + dV[min(max(i, 0), 340)]) * dt + np.sqrt(2 * kT * dt) * rng.normal()
    if step % 200 == 0:
        h = w * np.exp(-np.interp(x, grid, V) / dT) * np.exp(-0.5 * ((grid - x) / s) ** 2)
        V += h; dV += -h * (grid - x) / s ** 2
    if x * side < -0.5:
        crossings, side = crossings + 1, -side
F = -V * (dT + kT) / dT
print(f"crossings: {crossings} (without hills about {300000*dt*4/np.pi/np.sqrt(2)*np.exp(-10):.2f} expected)")
print(f"barrier from metadynamics: {F[np.abs(grid) < 0.05].mean() - F[np.abs(grid + 1) < 0.05].mean():.2f}  (exact 1.00)")
```

The choice of $\xi$ decides everything. If a slow motion is missing from it, the profile looks smooth and is wrong. Test: start runs at the top. Half of them should fall to each side.

:::quiz single
In metadynamics, your system crosses the barrier once and never returns, though the hills keep growing. What is the likely reason?
- [ ] The hills are too small
- [x] A second slow motion isn't covered by the collective variable
- [ ] The potential is wrong
- [ ] The run is too long
> The hidden motion got stuck in a new state. Hysteresis is the typical sign.
:::

## 24.4 Kinetic Monte Carlo

Once you know the states and the rates $k_{ij}$ between them, you can jump from state to state and skip the vibrations. For a state with total rate $K = \sum_jk_j$, the waiting time is exponentially distributed:

$$\boxed{\Delta t = -\frac{\ln u_1}{K},\qquad\text{event } j \text{ with probability } k_j/K.}$$

One step costs microseconds of computing and may cover milliseconds of real time. The method is exact *for the given list of rates*. What isn't in the list never happens. Adaptive versions search for new saddles on the way; with a learned potential, that has become affordable.

:::quiz multi
Which statements about kinetic Monte Carlo are true?
- [x] The time step is long when all rates are small
- [x] A pair of states joined by a tiny barrier can use up nearly all the steps
- [ ] It needs a thermostat
- [x] Forward and backward rates must obey detailed balance
> Two states with a small barrier flicker back and forth. Merge them into one.
:::

## 24.5 What a potential must know

A potential trained on MD near equilibrium has never seen a saddle point. Its error there can be ten times its test error. So:

1. **Put paths into the training set**: images from NEB runs, computed with DFT, and frames from metadynamics.
2. **Loop**: NEB with the potential, DFT on the images, retrain, until the barrier stops changing. Three rounds usually do.
3. **Report barriers separately**, with DFT values beside them. An overall force error says nothing about them.
4. **Check the committee along the path**: the spread usually peaks at the saddle.
5. **Mind the charge.** If the barrier changes the charge state or the spin, a potential without such variables gives an average of two surfaces.

## Applicability in 2D and 3D

Layers have their own rare events: sulfur vacancies hop in the sheet, adatoms diffuse on it, ions slide through the gap between layers, one stacking turns into another. Barriers on van der Waals surfaces are often below 50 meV. There transition state theory in its harmonic form fails, and direct MD is the right tool. For intercalated ions, let the distance between the layers relax along the path; a fixed distance can double the barrier.

## Challenge questions

1. **Derive $\Delta t = -\ln u/K$.**

:::answer Answer
The probability of no event until $t$ obeys $dP/dt = -KP$, so $P = e^{-Kt}$. This is uniform on $(0,1)$ when $t$ is the waiting time, so set $u = e^{-K\Delta t}$ and solve.
:::

2. **Why does the isotope effect of diffusion test Vineyard's formula?**

:::answer Answer
If all atoms of the moving kind are replaced, every frequency scales as $m^{-1/2}$. The product above has one factor more, so $k\propto m^{-1/2}$ and the barrier doesn't enter. Deviations show quantum effects (Module 25) or collective motion.
:::

## Plan your project: vacancy diffusion

**Brief.** A vacancy hops on a triangular lattice, as a chalcogen vacancy does in MoS₂. Barrier 0.8 eV to the six neighbours, attempt frequency 5 THz. Compute the diffusion coefficient from kinetic Monte Carlo at several temperatures, extract the activation energy, and compare with the exact $D = \frac14\Gamma a^2$.

**Plan before you code.** What are the states? How do you average the displacement over time? Which plot gives the barrier?

:::answer Full solution with line-by-line explanation

```python
import numpy as np

KB, nu, Eb, a = 8.617333e-5, 5e12, 0.8, 3.16
ang = np.arange(6) * np.pi / 3
hop = a * np.column_stack([np.cos(ang), np.sin(ang)])

def kmc(T, n_hops, walkers, rng):
    k = nu * np.exp(-Eb / (KB * T))                     # rate into one direction
    j = rng.integers(0, 6, (walkers, n_hops))           # all six rates are equal
    t = rng.exponential(1 / (6 * k), (walkers, n_hops)).sum(axis=1)
    R = hop[j].sum(axis=1)
    return np.mean(np.sum(R ** 2, axis=1)) / (4 * t.mean())     # Å^2/s

rng = np.random.default_rng(0)
Ts = np.array([600.0, 700.0, 800.0, 1000.0, 1200.0])
D = np.array([kmc(T, 400, 4000, rng) for T in Ts])
for T, d in zip(Ts, D):
    exact = 6 * nu * np.exp(-Eb / (KB * T)) * a * a / 4
    print(f"T = {T:5.0f} K   D = {d*1e-16:.2e} cm^2/s   exact {exact*1e-16:.2e}")
slope, icpt = np.polyfit(1 / (KB * Ts), np.log(D), 1)
print(f"activation energy {-slope:.3f} eV (put in: {Eb}),  D0 = {np.exp(icpt)*1e-16:.1e} cm^2/s")
print(f"one hop at 600 K takes {1e3/(6*nu*np.exp(-Eb/(KB*600))):.1e} ms, or {1e15/(6*nu*np.exp(-Eb/(KB*600))):.0e} MD steps of 1 fs")
```

**States.** All sites are equivalent, so the state is just the position, and the six rates never change. That allows drawing all hops at once with arrays. With defects or neighbours that block sites, the rates differ from step to step, and you need the loop of 24.4.

**Averaging.** Each walker has its own total time. For many hops the relative spread of the times is small, $1/\sqrt{400}$, so the mean time may be used.

**Arrhenius plot.** $\ln D$ against $1/k_BT$ is a straight line with slope $-E_b$. If your own data bend, more than one process is at work.
:::

## The research frontier

- **Learned collective variables** from the committor or from slow modes of short runs.
- **Reactive potentials** with charge and spin, for batteries and catalysis.
- **Off-lattice kinetic Monte Carlo** driven by universal potentials, with saddle searches on the fly.

**Read next.** Vineyard, *J. Phys. Chem. Solids* 3, 121 (1957). Henkelman, Uberuaga and Jónsson, *J. Chem. Phys.* 113, 9901 (2000). Barducci, Bussi and Parrinello, *Phys. Rev. Lett.* 100, 020603 (2008). Voter, in *Radiation Effects in Solids* (Springer, 2007).
