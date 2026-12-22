---
title: "Molecular Dynamics and Statistical Mechanics with ML Potentials"
part: Part V · Using Potentials in 2D and 3D
focus: ★★★ Essential
time: 7 h
summary: From forces to thermodynamics. Velocity Verlet derived from the Liouville operator, time step and energy drift, thermostats and barostats, structure and diffusion, the many-body heat current and Green-Kubo thermal conductivity, thermodynamic integration, quantum corrections, and stability tests specific to learned potentials.
---

A potential is a tool for sampling. This module derives the algorithms, and the checks that separate a good test error from a trustworthy simulation.

## 19.1 The integrator

Hamilton's equations are $\dot\Gamma = i\hat L\Gamma$ with the Liouville operator split into two solvable parts,

$$i\hat L = i\hat L_r+i\hat L_p = \sum_i\frac{\mathbf p_i}{M_i}\cdot\frac{\partial}{\partial\mathbf r_i}+\sum_i\mathbf F_i\cdot\frac{\partial}{\partial\mathbf p_i}.$$

Each part alone is a shift: $e^{i\hat L_r\Delta t}$ moves positions by $\mathbf p\Delta t/M$, $e^{i\hat L_p\Delta t}$ kicks momenta by $\mathbf F\Delta t$. They do not commute, but the symmetric (Trotter–Strang) product is accurate to second order:

$$e^{i\hat L\Delta t} = e^{i\hat L_p\Delta t/2}\,e^{i\hat L_r\Delta t}\,e^{i\hat L_p\Delta t/2}+O(\Delta t^3).$$

Applied to $\Gamma$, this **is** velocity Verlet: half kick, drift, new forces, half kick. Each factor is a shear in phase space with Jacobian 1 and the product is time-reversible and symplectic. It therefore conserves exactly a "shadow" Hamiltonian $\tilde H = H+O(\Delta t^2)$: the true energy *fluctuates* with amplitude $\propto\Delta t^2$ but does not drift.

**Stability limit.** For a harmonic mode $\omega$, one step is a linear map with trace $2-\omega^2\Delta t^2$ and determinant 1. The eigenvalues lie on the unit circle only if $|2-\omega^2\Delta t^2|\le2$, that is $\boxed{\Delta t<2/\omega_{max}}$. In practice $\Delta t\approx\frac1{15}$–$\frac1{20}$ of the shortest period: graphene (48 THz, 21 fs period) needs 1 fs, silicon 2 fs, systems with hydrogen 0.5 fs or less.

:::exercise Verlet and its stability limit
Write `verlet_ho(omega, dt, n)` for a unit-mass harmonic oscillator starting at $x = 1$, $v = 0$; return the array of energies after each step.

```python starter
import numpy as np

def verlet_ho(omega, dt, n):
    return np.zeros(n)
```

```python solution
import numpy as np

def verlet_ho(omega, dt, n):
    x, v, f, E = 1.0, 0.0, -omega ** 2, []
    for _ in range(n):
        v += 0.5 * dt * f
        x += dt * v
        f = -omega ** 2 * x
        v += 0.5 * dt * f
        E.append(0.5 * v * v + 0.5 * omega ** 2 * x * x)
    return np.array(E)
```

```python tests
import numpy as np
e1, e2 = verlet_ho(1.0, 0.1, 5000), verlet_ho(1.0, 0.05, 10000)
check(np.ptp(e1) < 2e-3 and e1[0] > 0.4, "energy fluctuates but does not drift")
check(abs(np.ptp(e1) / np.ptp(e2) - 4) < 0.1, "fluctuation scales as dt^2")
check(verlet_ho(1.0, 1.99, 400).max() < 1e3 and verlet_ho(1.0, 2.05, 400).max() > 1e6, "stable below dt = 2/omega, explodes above")
```

**Line by line.** The force is computed once per step, because the last force of a step is the first of the next. That one force call is almost the entire cost of MD with an MLIP.
:::

## 19.2 Energy drift: the first test of a potential

Run NVE and plot the total energy. A drift comes from a discontinuous energy (cutoff, neighbour limit), non-conservative forces (Module 14), single-precision round-off, or a time step that is too long. If halving $\Delta t$ reduces fluctuations fourfold but leaves the drift, the potential is at fault.

:::widget mdlive
:::

:::quiz single
In NVE with a new MLIP the energy fluctuation falls by a factor of 4 when Δt is halved, but a linear drift remains unchanged. Conclusion?
- [ ] The time step is still too long
- [x] The integrator is fine; the forces are not the exact gradient of a smooth energy
- [ ] The thermostat is wrong
- [ ] The system is too small
> The Δt² scaling confirms the integrator. A drift independent of Δt points to the potential: discontinuities or non-gradient forces.
:::

## 19.3 Temperature and pressure

**Langevin**: $M\ddot{\mathbf r} = \mathbf F-\gamma M\dot{\mathbf r}+\sqrt{2\gamma Mk_BT}\,\boldsymbol\xi(t)$. The noise strength follows from the fluctuation–dissipation theorem: for a free particle $\frac{d}{dt}\langle v^2\rangle = -2\gamma\langle v^2\rangle+2\gamma k_BT/M$, stationary at $\langle v^2\rangle = k_BT/M$. The exact solution over $\Delta t$, $v\to e^{-\gamma\Delta t}v+\sqrt{(1-e^{-2\gamma\Delta t})k_BT/M}\,\xi$, inserted between two half drifts gives the BAOAB scheme used in `mlip.verlet`.

**Nosé–Hoover**: a friction $\zeta$ with its own dynamics, $\dot\zeta = (2K-N_fk_BT)/Q$. Deterministic and good for dynamics; use chains for small or stiff systems. **Pressure control**: Parrinello–Rahman or stochastic cell rescaling. For 2D couple **only the in-plane cell** and target zero in-plane stress.

Do not compute diffusion or thermal conductivity with a strongly damped Langevin thermostat: friction changes the dynamics. Equilibrate in NVT, measure in NVE.

## 19.4 Structure and diffusion

**Radial distribution** in 3D and 2D:

$$g_{3D}(r) = \frac{\langle n(r,r+dr)\rangle}{4\pi r^2dr\,\rho},\qquad g_{2D}(r) = \frac{\langle n(r,r+dr)\rangle}{2\pi r\,dr\,\rho_{2D}} .$$

**Diffusion**: $D = \lim_{t\to\infty}\frac{1}{2d\,t}\langle|\mathbf r(t)-\mathbf r(0)|^2\rangle$, with $d = 3$ or $d = 2$. Finite-size correction in 3D: $D_\infty = D_L+2.837\,k_BT/6\pi\eta L$. In 2D the correction grows with $\ln L$.

```python
import numpy as np
from mlip import graphene, GrapheneToy, velocities, verlet, neighbors, KB
pot = GrapheneToy(); s = graphene(n=4); v = velocities(s, 600, 1)
s, v, _ = verlet(s, pot, v, 0.8, 1500, gamma=0.02, T=600)                       # equilibrate (NVT)
h2, bl, T = [], [], []
for k in range(60):
    s, v, log = verlet(s, pot, v, 0.8, 50, gamma=0.005, T=600, seed=k)
    z = s.pos[:, 2] - s.pos[:, 2].mean(); h2.append((z ** 2).mean()); bl.append(neighbors(s, 1.9)[3].mean())
    T.append(2 * log[:, 1].mean() / (3 * len(s) * KB))
print(f"temperature {np.mean(T):.0f} K;  mean bond {np.mean(bl):.4f} A (0 K: {pot.r0:.4f});  rms height {np.sqrt(np.mean(h2)):.3f} A")
# harmonic plate theory: <h^2> = (kT / A) sum_q 1/(kappa q^4), fixed cell
b = 2 * np.pi * np.linalg.inv(s.cell).T; A = np.linalg.norm(np.cross(s.cell[0], s.cell[1])); kappa = 0.873 * pot.K
q = np.array([i * b[0] + j * b[1] for i in range(-2, 3) for j in range(-2, 3) if (i, j) != (0, 0)]); q2 = (q ** 2).sum(1)
q2 = np.sort(q2)[:len(s) // 2 - 1]
print(f"plate theory with kappa = {kappa:.2f} eV: rms height {np.sqrt(KB * 600 / A * np.sum(1 / (kappa * q2 ** 2))):.3f} A")
```

The simulated height agrees with harmonic plate theory within a few per cent, and the bonds expand thermally while the cell is fixed. The temperature of a 32-atom cell fluctuates by about 14 % ($\sqrt{2/3N}$), so its short average deviates from 600 K. In larger cells anharmonicity stiffens the long waves and the harmonic formula fails: Module 21.

## 19.5 Thermal conductivity: Green–Kubo

$$\kappa_{\alpha\beta} = \frac{V}{k_BT^2}\int_0^\infty\langle J_\alpha(0)J_\beta(t)\rangle\,dt .$$

For 2D the volume is $V = A\,h$ with a *convention* for the thickness $h$ (3.35 Å for graphene). Always state it, or give the sheet conductance $\kappa h$.

**The heat current for a many-body potential.** Start from $\mathbf J = \frac1V\frac d{dt}\sum_i\mathbf r_i\mathcal E_i$ with $\mathcal E_i = \frac12M_iv_i^2+\varepsilon_i$:

$$V\mathbf J = \sum_i\mathbf v_i\mathcal E_i+\sum_i\mathbf r_i\dot{\mathcal E}_i .$$

With $\mathbf g_{ij} = \partial\varepsilon_i/\partial\mathbf r_{ij}$ (Module 02), $\dot\varepsilon_i = \sum_j\mathbf g_{ij}\cdot(\mathbf v_j-\mathbf v_i)$, and $\mathbf F_i\cdot\mathbf v_i = \sum_j(\mathbf g_{ij}-\mathbf g_{ji})\cdot\mathbf v_i$. Add them:

$$\dot{\mathcal E}_i = \sum_j\big(\mathbf g_{ij}\cdot\mathbf v_j-\mathbf g_{ji}\cdot\mathbf v_i\big).$$

Multiply by $\mathbf r_i$, sum, and exchange the names $i\leftrightarrow j$ in the first term:

$$\sum_{ij}\mathbf r_i(\mathbf g_{ij}\cdot\mathbf v_j) = \sum_{ij}\mathbf r_j(\mathbf g_{ji}\cdot\mathbf v_i)\;\Rightarrow\;\boxed{\;V\mathbf J = \sum_i\mathbf v_i\mathcal E_i+\sum_{i}\sum_j\mathbf r_{ij}\,\big(\mathbf g_{ji}\cdot\mathbf v_i\big)\;},\qquad\mathbf r_{ij} = \mathbf r_j-\mathbf r_i .$$

Only relative vectors remain, so the result is valid with periodic boundaries.

The combination $\mathbf g_{ji}$ (derivative of the *neighbour's* energy) matters. The pair-potential formula with the symmetric virial, used by default in some codes, is wrong for many-body potentials and underestimates $\kappa$ of 2D materials by up to a factor of 2–3. For message-passing models, $\varepsilon_i$ depends on atoms two or more cutoffs away and the sum must run over those as well.

**Alternatives**: homogeneous non-equilibrium MD (HNEMD, used with NEP), direct non-equilibrium MD, or the Boltzmann equation with third-order force constants.

:::quiz multi
Which statements about Green–Kubo with an MLIP are correct?
- [x] The heat current must use the many-body form with $\partial\varepsilon_j/\partial\mathbf r_{ji}$
- [x] For monolayers the thickness is a convention that must be stated
- [ ] It works with models that predict only forces
- [x] Classical MD overestimates the heat capacity below the Debye temperature
> The current needs atomic energies. Different partitions of E into ε_i give different currents but the same κ (gauge invariance).
:::

## 19.6 Free energies

Energies do not decide phase stability at finite $T$; free energies do. **Thermodynamic integration** from a reference $E_0$ with known free energy (Einstein crystal), using $E_\lambda = (1-\lambda)E_0+\lambda E$:

$$\frac{dF}{d\lambda} = -k_BT\,\frac1{Z_\lambda}\frac{dZ_\lambda}{d\lambda} = \Big\langle\frac{\partial E_\lambda}{\partial\lambda}\Big\rangle_\lambda\;\Rightarrow\;F-F_0 = \int_0^1\langle E-E_0\rangle_\lambda\,d\lambda .$$

**Correcting to DFT.** The MLIP free energy can be upgraded with a small number of DFT energies on MLIP snapshots by free-energy perturbation, $F_{DFT}-F_{ML} = -k_BT\ln\langle e^{-(E_{DFT}-E_{ML})/k_BT}\rangle_{ML}$, which converges if the spread of $E_{DFT}-E_{ML}$ is of the order of $k_BT$ for the whole cell.

**Nuclear quantum effects.** Classical MD gives $C_V = 3k_B$ per atom at any temperature. Graphene's Debye temperature is about 2000 K, so at 300 K quantum effects are strong. Use path-integral MD (i-PI with an MLIP: affordable now), a quantum thermostat, or harmonic correction factors.

## 19.7 Stability tests for learned potentials

Low force errors do not guarantee stable MD: a single hole in the energy surface is enough. Before production:

1. **Dimer curves** for all element pairs from 0.5 Å to $r_c$: repulsive wall, no spurious minima. Add a ZBL repulsion if needed.
2. **Hot run**: 100 ps at 1.5 times the target temperature.
3. **NVE drift** < 0.1 meV/atom/ps.
4. **Compression and tension** ±10 %.
5. **Recompute** 20 random production frames with DFT.

## Applicability in 2D and 3D

- **3D**: melting points by two-phase coexistence, ionic diffusion, amorphisation, shock. Cells of $10^3$–$10^6$ atoms.
- **2D**: never let the barostat act on $z$. Remove the drift of the centre of mass *and* rotation about in-plane axes. Finite-size effects are stronger: long flexural waves need cells of 100–1000 Å. Use a time step suited to stiff in-plane modes even if the interest is in slow bending.

:::quiz single
An NPT run of MoS₂ with an isotropic barostat gives a shrinking vacuum and finally a bulk-like stack. What is the fix?
- [ ] Use a shorter time step
- [x] Couple the barostat to the in-plane cell vectors only
- [ ] Increase the cutoff
- [ ] Use float64
> There is no pressure to be balanced by the vacuum: the average stress along z is the ideal-gas-like kinetic pressure divided by the cell height. Fix L_z.
:::

## Review quiz

:::quiz single
Velocity Verlet is stable for a harmonic mode if
- [ ] $\Delta t<\omega$
- [ ] $\Delta t<1/T$
- [ ] always
- [x] $\Delta t<2/\omega$
> Trace of the one-step map must stay within ±2.
:::

:::quiz single
The energy error of a symplectic integrator
- [ ] is exactly zero
- [x] oscillates with amplitude ∝ Δt²
- [ ] is proportional to temperature only
- [ ] grows linearly always
> A shadow Hamiltonian is conserved.
:::

:::quiz multi
For thermal conductivity by Green–Kubo use
- [ ] a strongly damped Langevin thermostat
- [x] long correlation times
- [x] NVE after equilibration
- [x] the many-body heat current
> Friction destroys the correlations being measured.
:::

:::quiz single
In 2D the ideal-gas shell normalisation of g(r) is
- [ ] $\pi r^2$
- [x] $2\pi r\,dr\,\rho_{2D}$
- [ ] $dr$
- [ ] $4\pi r^2dr\,\rho$
> The area of a ring.
:::

:::quiz single
Free-energy perturbation from MLIP to DFT converges quickly when
- [x] the spread of the energy difference is of order $k_BT$ for the whole cell
- [ ] T = 0
- [ ] the MLIP is linear
- [ ] the cell is infinite
> Constant offsets do not matter, fluctuations do.
:::

## Challenge questions

1. **How long to simulate?** A flexural mode of wavelength 100 Å in graphene: estimate its period.

:::answer Answer
$\omega = \sqrt{\kappa_b/\rho}\,q^2$ with $\kappa_b = 1.5$ eV, $\rho = 2\times12/5.24 = 4.58$ amu/Å², $q = 2\pi/100 = 0.063$ Å⁻¹. $\sqrt{1.5/4.58}\cdot0.00395 = 0.00226$ in $\sqrt{\text{eV/Å}^2\text{/amu}}$, times 15.6 THz = 0.035 THz: a period of 28 ps. To sample 100 periods one needs about 3 ns; for a 500 Å wavelength 25 times more.
:::

2. **Variance requirement.** Why does direct free-energy perturbation to DFT fail for a 1000-atom cell with an error of 2 meV/atom?

:::answer Answer
If errors are independent between atoms, the total energy difference fluctuates with $\sqrt{1000}\times2 = 63$ meV; at 300 K, $k_BT = 26$ meV and $e^{-\Delta/k_BT}$ varies by an order of magnitude: borderline. If errors are correlated (2 meV/atom systematic but *constant*), they cancel. Use smaller cells for the correction, since the correction per atom converges fast.
:::

**Read next.** Frenkel and Smit, *Understanding Molecular Simulation* (3rd ed., 2023). Tuckerman, *Statistical Mechanics: Theory and Molecular Simulation*. Fan et al., *Phys. Rev. B* 92, 094301 (2015) (many-body heat current). Langer et al., *Phys. Rev. B* 108, L100302 (2023) (heat flux for semilocal models). Fu et al., "Forces are not enough", *TMLR* (2023).
