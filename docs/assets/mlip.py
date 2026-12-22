"""mlip: the course library for Machine-Learning Potentials Mastery.

Small, readable implementations of the methods taught in the course. NumPy only, so everything runs in the browser
(Pyodide) and on any computer.  Units: eV, Angstrom, atomic mass units; time in fs where stated.

Sections
  1. Structures and neighbour lists      System, fcc, bcc, diamond, graphene, hbn, supercell, rattle, neighbors
  2. Cutoffs and radial functions        fcut, dfcut, poly_cutoff, bessel, dbessel
  3. Reference potentials ("fake DFT")   LennardJones, Morse, StillingerWeber, GrapheneToy, numerical_forces
  4. Descriptors with exact gradients    acsf, power_spectrum, design_matrix, ridge
  5. Spherical harmonics and SO(3)       real_sph_harm, wigner_d, random_rotation, coupling
  6. Automatic differentiation           Tensor, grad (gradients of gradients work, so forces can be trained)
  7. Molecular dynamics and lattice      verlet, langevin, phonon_bands, force_constants, elastic_2d, relax_energy
"""
from __future__ import annotations

import numpy as np

KB = 8.617333262e-5                 # eV / K
ACC = 9.648533212e-3                # (eV / A / amu) in A / fs^2
THZ = 15.633302                     # sqrt(eV / A^2 / amu) in THz (ordinary frequency nu = omega / 2 pi)


# ================================================================================ 1. structures and neighbour lists
class System:
    """Positions (n, 3), cell (3, 3) with lattice vectors as rows, periodic directions, atomic types and masses."""

    def __init__(self, pos, cell=None, pbc=(True, True, True), types=None, mass=1.0):
        self.pos = np.array(pos, dtype=float).reshape(-1, 3)
        self.cell = np.array(cell if cell is not None else 100.0 * np.eye(3), dtype=float)
        self.pbc = tuple(bool(p) for p in (pbc if cell is not None else (0, 0, 0)))
        self.types = np.zeros(len(self.pos), dtype=int) if types is None else np.array(types, dtype=int)
        self.mass = np.broadcast_to(np.asarray(mass, dtype=float), (len(self.pos),)).copy()

    def __len__(self):
        return len(self.pos)

    def copy(self, pos=None, cell=None):
        return System(self.pos if pos is None else pos, self.cell if cell is None else cell,
                      self.pbc, self.types, self.mass) if any(self.pbc) or cell is not None else \
            System(self.pos if pos is None else pos, None, (0, 0, 0), self.types, self.mass)

    def strained(self, eps):
        """Apply the strain matrix eps to the positions and to the cell (row vectors r -> r (1 + eps)^T)."""
        F = np.eye(3) + np.asarray(eps, dtype=float)
        return System(self.pos @ F.T, self.cell @ F.T, self.pbc, self.types, self.mass)


def supercell(s: System, n):
    n = np.broadcast_to(np.asarray(n, dtype=int), (3,))
    sh = np.array([[i, j, k] for i in range(n[0]) for j in range(n[1]) for k in range(n[2])]) @ s.cell
    pos = (sh[:, None, :] + s.pos[None]).reshape(-1, 3)
    return System(pos, s.cell * n[:, None], s.pbc, np.tile(s.types, len(sh)), np.tile(s.mass, len(sh)))


def fcc(a, n=1, mass=1.0):
    return supercell(System(a * np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]), a * np.eye(3), mass=mass), n)


def bcc(a, n=1, mass=1.0):
    return supercell(System(a * np.array([[0, 0, 0], [.5, .5, .5]]), a * np.eye(3), mass=mass), n)


def diamond(a=5.431, n=1, mass=28.0855):
    f = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    return supercell(System(a * np.vstack([f, f + .25]), a * np.eye(3), mass=mass), n)


def graphene(a=2.46, n=1, vacuum=20.0, mass=12.011, types=(0, 0)):
    """A honeycomb monolayer in the xy plane, periodic in x and y only (types = (0, 1) gives an hBN-like sheet)."""
    cell = np.array([[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, vacuum]])
    pos = np.array([[0, 0, 0], [a / 2, a / (2 * np.sqrt(3)), 0]]) + [0, 0, vacuum / 2]
    return supercell(System(pos, cell, (1, 1, 0), types, mass), (n, n, 1) if np.isscalar(n) else n)


def rattle(s: System, amp, seed=0):
    return s.copy(pos=s.pos + amp * np.random.default_rng(seed).standard_normal(s.pos.shape))


def neighbors(s: System, rc: float):
    """All pairs within rc including periodic images: i, j, D (vector from i to j) and d = |D|.  Sorted by i."""
    recip = np.linalg.inv(s.cell).T
    heights = 1 / np.linalg.norm(recip, axis=1)                       # distance between opposite cell faces
    frac = s.pos @ recip.T
    spread = np.ceil(np.ptp(frac, axis=0)).astype(int)
    N = [int(np.ceil(rc / h)) + w if p else 0 for h, p, w in zip(heights, s.pbc, spread)]
    sh = np.array([[a, b, c] for a in range(-N[0], N[0] + 1) for b in range(-N[1], N[1] + 1)
                   for c in range(-N[2], N[2] + 1)]) @ s.cell
    ii, jj, DD = [], [], []
    for i in range(len(s)):
        D = (s.pos[None, :, :] - s.pos[i]) + sh[:, None, :]
        d2 = np.einsum("abc,abc->ab", D, D)
        S, J = np.nonzero((d2 < rc * rc) & (d2 > 1e-12))
        ii.append(np.full(len(J), i)); jj.append(J); DD.append(D[S, J])
    i, j, D = np.concatenate(ii), np.concatenate(jj), np.vstack(DD)
    return i, j, D, np.sqrt(np.einsum("ab,ab->a", D, D))


def triplets(i, n):
    """Index pairs (p, q), p != q, of neighbour entries that share the same central atom (i must be sorted)."""
    start = np.searchsorted(i, np.arange(n + 1))
    P, Q = [], []
    for a in range(n):
        idx = np.arange(start[a], start[a + 1])
        p, q = np.meshgrid(idx, idx, indexing="ij")
        m = p != q
        P.append(p[m]); Q.append(q[m])
    return (np.concatenate(P), np.concatenate(Q)) if P else (np.zeros(0, int), np.zeros(0, int))


def scatter(idx, val, n):
    out = np.zeros((n,) + val.shape[1:])
    np.add.at(out, idx, val)
    return out


# ================================================================================ 2. cutoffs and radial functions
def fcut(r, rc):
    """Cosine cutoff: (1 + cos(pi r / rc)) / 2 inside rc."""
    r = np.asarray(r, dtype=float)
    return np.where(r < rc, 0.5 * (1 + np.cos(np.pi * r / rc)), 0.0)


def dfcut(r, rc):
    r = np.asarray(r, dtype=float)
    return np.where(r < rc, -0.5 * np.pi / rc * np.sin(np.pi * r / rc), 0.0)


def poly_cutoff(r, rc, p=6):
    """Polynomial cutoff of DimeNet/NequIP/MACE: value, first and second derivative vanish at rc."""
    x = np.asarray(r, dtype=float) / rc
    y = 1 - (p + 1) * (p + 2) / 2 * x ** p + p * (p + 2) * x ** (p + 1) - p * (p + 1) / 2 * x ** (p + 2)
    return np.where(x < 1, y, 0.0)


def bessel(r, n_max, rc):
    """g_n(r) = sqrt(2/rc) sin(n pi r/rc)/r * fcut(r), n = 1..n_max; shape (len(r), n_max)."""
    r = np.atleast_1d(np.asarray(r, dtype=float))[:, None]
    k = np.pi * np.arange(1, n_max + 1)[None] / rc
    return np.sqrt(2 / rc) * np.sin(k * r) / r * fcut(r, rc)


def dbessel(r, n_max, rc):
    r = np.atleast_1d(np.asarray(r, dtype=float))[:, None]
    k = np.pi * np.arange(1, n_max + 1)[None] / rc
    s, c = np.sin(k * r), np.cos(k * r)
    return np.sqrt(2 / rc) * ((k * c / r - s / r ** 2) * fcut(r, rc) + s / r * dfcut(r, rc))


def legendre(x, l_max):
    """P_l(x) and P_l'(x) for l = 0..l_max; each of shape (len(x), l_max + 1)."""
    x = np.asarray(x, dtype=float)
    P, dP = np.ones((len(x), l_max + 1)), np.zeros((len(x), l_max + 1))
    if l_max >= 1:
        P[:, 1], dP[:, 1] = x, 1.0
    for l in range(2, l_max + 1):
        P[:, l] = ((2 * l - 1) * x * P[:, l - 1] - (l - 1) * P[:, l - 2]) / l
        dP[:, l] = dP[:, l - 2] + (2 * l - 1) * P[:, l - 1]
    return P, dP


# ================================================================================ 3. reference potentials
class _Pair:
    def compute(self, s):
        """Energy, forces (n, 3) and virial (3, 3) = sum over pairs of -(1/2) dE/dD_a D_b."""
        i, j, D, d = neighbors(s, self.rc)
        e, de = self.pair(d)
        g = (0.5 * de / d)[:, None] * D                               # dE/dD for each directed pair
        F = scatter(i, g, len(s)) - scatter(j, g, len(s))
        return 0.5 * e.sum(), F, -g.T @ D

    def energy(self, s):
        return self.compute(s)[0]


class LennardJones(_Pair):
    """4 eps [(sigma/r)^12 - (sigma/r)^6], value and slope shifted to zero at rc."""

    def __init__(self, eps=0.0104, sigma=3.40, rc=8.5):
        self.eps, self.sigma, self.rc = eps, sigma, rc
        self.v0, self.dv0 = self._raw(np.array(rc))

    def _raw(self, r):
        x = (self.sigma / r) ** 6
        return 4 * self.eps * (x * x - x), 4 * self.eps * (-12 * x * x + 6 * x) / r

    def pair(self, r):
        e, de = self._raw(r)
        return e - self.v0 - self.dv0 * (r - self.rc), de - self.dv0


class Morse(_Pair):
    """D[(1 - exp(-a (r - r0)))^2 - 1] times a cosine cutoff."""

    def __init__(self, D=6.0, a=1.92, r0=1.42, rc=2.1):
        self.D, self.a, self.r0, self.rc = D, a, r0, rc

    def pair(self, r):
        x = np.exp(-self.a * (r - self.r0))
        v, dv = self.D * ((1 - x) ** 2 - 1), 2 * self.D * self.a * x * (1 - x)
        return v * fcut(r, self.rc), dv * fcut(r, self.rc) + v * dfcut(r, self.rc)


class StillingerWeber:
    """Stillinger-Weber silicon (Phys. Rev. B 31, 5262 (1985)): a genuine three-body potential, our bulk 'fake DFT'."""
    eps, sigma, a, lam, gam, A, B = 2.1683, 2.0951, 1.80, 21.0, 1.20, 7.049556277, 0.6022245584

    def __init__(self, cos0=-1 / 3):
        self.cos0, self.rc = cos0, self.a * self.sigma

    def compute(self, s):
        n = len(s)
        i, j, D, d = neighbors(s, self.rc * (1 - 1e-9))
        r = d / self.sigma
        ex = np.exp(1 / (r - self.a))
        v = self.A * (self.B * r ** -4 - 1) * ex
        dv = -4 * self.A * self.B * r ** -5 * ex - v / (r - self.a) ** 2
        g = (0.5 * self.eps * dv / self.sigma / d)[:, None] * D
        E = 0.5 * self.eps * v.sum()
        # three-body: sum over ordered pairs of neighbours, factor 1/2
        p, q = triplets(i, n)
        h = np.exp(self.gam / (r - self.a))
        dh = -self.gam / (r - self.a) ** 2 * h / self.sigma
        u = D / d[:, None]
        c = np.einsum("ab,ab->a", u[p], u[q])
        w = c - self.cos0
        pre = 0.5 * self.eps * self.lam
        E += pre * np.sum(h[p] * h[q] * w ** 2)
        gp = 2 * pre * ((dh[p] * h[q] * w ** 2)[:, None] * u[p] + (2 * h[p] * h[q] * w / d[p])[:, None] * (u[q] - c[:, None] * u[p]))
        g = g + scatter(p, gp, len(d))
        F = scatter(i, g, n) - scatter(j, g, n)
        return E, F, -g.T @ D

    def energy(self, s):
        return self.compute(s)[0]


class GrapheneToy:
    """A transparent model of a honeycomb monolayer, our two-dimensional 'fake DFT':
        E = sum_bonds Morse(r) + (K/2) sum_i | sum_j w(r_ij) D_ij |^2,   w = cutoff normalised to 1 at r0.
    The second term vanishes for the flat sheet and gives it a bending rigidity (kappa = 0.87 A^2 x K, about 1.5 eV)."""

    def __init__(self, D=6.0, a=1.92, r0=2.46 / np.sqrt(3), rc=2.1, K=1.72):
        self.r0, self.rc, self.K = r0, rc, K
        self.D, self.a = D, a
        self.morse = Morse(D, a, r0, rc)

    def _w(self, r):
        """1 below 1.25 r0, smoothly to 0 at rc."""
        r1 = 1.25 * self.r0
        x = np.clip((r - r1) / (self.rc - r1), 0, 1)
        return 1 - x ** 3 * (10 - 15 * x + 6 * x * x), -30 * x ** 2 * (1 - x) ** 2 / (self.rc - r1)

    def compute(self, s):
        n = len(s)
        i, j, D, d = neighbors(s, self.rc)
        w, dw = self._w(d)
        x = np.exp(-self.a * (d - self.r0))
        v, dv = self.D * ((1 - x) ** 2 - 1), 2 * self.D * self.a * x * (1 - x)
        g = (0.5 * (dv * w + v * dw) / d)[:, None] * D
        S = scatter(i, w[:, None] * D, n)
        E = 0.5 * np.sum(v * w) + 0.5 * self.K * np.sum(S * S)
        SD = np.einsum("ab,ab->a", S[i], D)
        g = g + self.K * (w[:, None] * S[i] + (dw * SD / d)[:, None] * D)
        F = scatter(i, g, n) - scatter(j, g, n)
        return E, F, -g.T @ D

    def energy(self, s):
        return self.compute(s)[0]


def numerical_forces(energy, s: System, h=1e-4):
    F = np.zeros_like(s.pos)
    for a in range(len(s)):
        for c in range(3):
            p = s.pos.copy(); p[a, c] += h; ep = energy(s.copy(pos=p))
            p[a, c] -= 2 * h; F[a, c] = -(ep - energy(s.copy(pos=p))) / (2 * h)
    return F


# ================================================================================ 4. descriptors with exact gradients
def _assemble(n, i, j, p, q, two, dtwo, three, dA, dB, dC, u, d, c, grad):
    """Collect 2-body columns two(r_p) and 3-body columns three(r_p, r_q, cos) and their Cartesian gradients.
    Returns G (n, k) and dG (n, k, n, 3) with dG[a, k, b] = d G[a, k] / d pos[b]."""
    G = np.hstack([scatter(i, two, n), scatter(i[p], three, n)])
    if not grad:
        return G, None
    k2, k3 = two.shape[1], three.shape[1]
    dG = np.zeros((n, k2 + k3, n, 3))
    ge = dtwo[:, :, None] * u[:, None, :]                              # d two / d D
    np.add.at(dG, (i[:, None], np.arange(k2)[None], j[:, None]), ge)
    np.add.at(dG, (i[:, None], np.arange(k2)[None], i[:, None]), -ge)
    # d three / d D_p and d D_q
    vp = (u[q] - c[:, None] * u[p]) / d[p][:, None]
    vq = (u[p] - c[:, None] * u[q]) / d[q][:, None]
    gp = dA[:, :, None] * u[p][:, None, :] + dC[:, :, None] * vp[:, None, :]
    gq = dB[:, :, None] * u[q][:, None, :] + dC[:, :, None] * vq[:, None, :]
    # reduce triplets to (central atom, moved atom) blocks before scattering
    for g3, other in ((gp, j[p]), (gq, j[q])):
        key = i[p] * n + other
        flat = np.zeros((n * n, k3 * 3))
        order = np.argsort(key, kind="stable"); ks = key[order]
        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]) if len(ks) else np.zeros(0, int)
        if len(ks):
            flat[ks[starts]] = np.add.reduceat(g3.reshape(len(key), -1)[order], starts, axis=0)
        blk = flat.reshape(n, n, k3, 3)
        dG[:, k2:] += blk.transpose(0, 2, 1, 3)
        dG[np.arange(n), k2:, np.arange(n)] -= blk.sum(1)
    return G, dG


def acsf(s: System, rc, etas=(0.5, 2.0), shifts=(0.0,), zetas=(1, 4), lambdas=(1, -1), eta3=0.1, grad=True):
    """Behler-Parrinello symmetry functions: radial G2(eta, R_s) and wide-angular G5(zeta, lambda)."""
    n = len(s)
    i, j, D, d = neighbors(s, rc)
    u = D / d[:, None]
    f, df = fcut(d, rc), dfcut(d, rc)
    cols, dcols = [], []
    for e in etas:
        for R in shifts:
            x = np.exp(-e * (d - R) ** 2)
            cols.append(x * f); dcols.append(x * (df - 2 * e * (d - R) * f))
    two, dtwo = np.stack(cols, 1), np.stack(dcols, 1)
    p, q = triplets(i, n)
    c = np.einsum("ab,ab->a", u[p], u[q])
    h, dh = np.exp(-eta3 * d ** 2) * f, np.exp(-eta3 * d ** 2) * (df - 2 * eta3 * d * f)
    T, A, B, C = [], [], [], []
    for z in zetas:
        for lam in lambdas:
            b = np.maximum(1 + lam * c, 0)
            ang, dang = 0.5 * 2.0 ** (1 - z) * b ** z, 0.5 * 2.0 ** (1 - z) * z * lam * b ** (z - 1)
            T.append(ang * h[p] * h[q]); A.append(ang * dh[p] * h[q]); B.append(ang * h[p] * dh[q]); C.append(dang * h[p] * h[q])
    st = lambda x: np.stack(x, 1)  # noqa: E731
    return _assemble(n, i, j, p, q, two, dtwo, st(T), st(A), st(B), st(C), u, d, c, grad)


def power_spectrum(s: System, rc, n_max=4, l_max=3, grad=True, n3=None):
    """Two-body densities c_n = sum_j g_n(r_ij) and the power spectrum
        p_{n n' l} = sum_{j != k} g_n(r_ij) g_n'(r_ik) P_l(cos theta_jik),  n <= n',
    the rotation invariants behind SOAP, SNAP, ACE (nu = 2) and NEP, evaluated with the addition theorem."""
    n = len(s)
    n3 = n_max if n3 is None else n3
    i, j, D, d = neighbors(s, rc)
    u = D / d[:, None]
    g, dg = bessel(d, n_max, rc), dbessel(d, n_max, rc)
    p, q = triplets(i, n)
    c = np.einsum("ab,ab->a", u[p], u[q])
    P, dP = legendre(c, l_max)
    T, A, B, C = [], [], [], []
    for a in range(n3):
        for b in range(a, n3):
            ga, gb, da, db = g[p, a], g[q, b], dg[p, a], dg[q, b]
            for l in range(l_max + 1):
                T.append(ga * gb * P[:, l]); A.append(da * gb * P[:, l]); B.append(ga * db * P[:, l]); C.append(ga * gb * dP[:, l])
    st = lambda x: np.stack(x, 1)  # noqa: E731
    return _assemble(n, i, j, p, q, g, dg, st(T), st(A), st(B), st(C), u, d, c, grad)


def design_matrix(systems, desc, forces=True, w_e=1.0, w_f=1.0):
    """Rows for a linear potential E = sum_i [c0 + c . B_i]: one energy row per structure (per atom) and 3n force rows."""
    rows = []
    for s in systems:
        G, dG = desc(s, grad=forces)
        rows.append(w_e * np.r_[1.0, G.mean(0)][None])
        if forces:
            dE = dG.sum(0)                                             # (k, n, 3)
            rows.append(w_f * np.hstack([np.zeros((3 * len(s), 1)), -dE.reshape(dE.shape[0], -1).T]))
    return np.vstack(rows)


def targets(systems, pot, forces=True, w_e=1.0, w_f=1.0):
    y = []
    for s in systems:
        E, F, _ = pot.compute(s)
        y.append([w_e * E / len(s)])
        if forces:
            y.append(w_f * F.ravel())
    return np.concatenate(y)


def ridge(A, y, lam=1e-8):
    """Regularised least squares with column scaling, solved by SVD."""
    sc = np.sqrt((A ** 2).mean(0)) + 1e-300
    U, S, Vt = np.linalg.svd(A / sc, full_matrices=False)
    return (Vt.T @ (S / (S ** 2 + lam * S[0] ** 2) * (U.T @ y))) / sc


class LinearPotential:
    """E = sum_i (c0 + c . B_i) with B from any descriptor function desc(system, grad=...)."""

    def __init__(self, desc, coef):
        self.desc, self.c = desc, np.asarray(coef)

    def compute(self, s):
        G, dG = self.desc(s, grad=True)
        E = len(s) * self.c[0] + G.sum(0) @ self.c[1:]
        return E, -np.einsum("k,akbc->bc", self.c[1:], dG), None

    def energy(self, s):
        return len(s) * self.c[0] + self.desc(s, grad=False)[0].sum(0) @ self.c[1:]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ================================================================================ 5. spherical harmonics and SO(3)
def real_sph_harm(v, l_max):
    """Orthonormal real spherical harmonics of the directions v (m, 3), ordered l = 0..l_max, m = -l..l; shape (m, (l_max+1)^2)."""
    v = np.atleast_2d(np.asarray(v, dtype=float))
    x, y, z = (v / np.linalg.norm(v, axis=1, keepdims=True)).T
    # (x + i y)^m = C_m + i S_m, and P_l^m / sin^m by recursion
    C, S = [np.ones_like(x)], [np.zeros_like(x)]
    for m in range(l_max):
        C.append(x * C[-1] - y * S[-1]); S.append(x * S[-1] + y * C[-2])
    from math import factorial, pi, sqrt
    Q = {}
    for m in range(l_max + 1):
        Q[m, m] = np.full_like(x, float(np.prod(np.arange(1, 2 * m, 2))) if m else 1.0)
        if m < l_max:
            Q[m + 1, m] = (2 * m + 1) * z * Q[m, m]
        for l in range(m + 2, l_max + 1):
            Q[l, m] = ((2 * l - 1) * z * Q[l - 1, m] - (l + m - 1) * Q[l - 2, m]) / (l - m)
    out = []
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            a = abs(m)
            N = sqrt((2 * l + 1) / (4 * pi) * factorial(l - a) / factorial(l + a)) * (sqrt(2) if m else 1)
            out.append(N * Q[l, a] * (S[a] if m < 0 else C[a]))
    return np.stack(out, 1)


def random_rotation(seed=0):
    q = np.random.default_rng(seed).standard_normal(4); w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def wigner_d(l, R):
    """Real Wigner matrix D with Y_l(R v) = D Y_l(v), found from the defining equation by least squares."""
    v = np.random.default_rng(1).standard_normal((6 * (2 * l + 1), 3))
    A, B = real_sph_harm(v, l)[:, l * l:], real_sph_harm(v @ np.asarray(R).T, l)[:, l * l:]
    return np.linalg.lstsq(A, B, rcond=None)[0].T


def coupling(l1, l2, l3):
    """Real coupling tensor C (2l1+1, 2l2+1, 2l3+1), unit norm: the unique tensor invariant under simultaneous rotation
    of its three indices (real Clebsch-Gordan coefficients up to sign).  Zero if the triangle rule fails."""
    if not abs(l1 - l2) <= l3 <= l1 + l2:
        return np.zeros((2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1))
    M = 0
    for k in range(3):
        R = random_rotation(k + 5)
        K = np.kron(np.kron(wigner_d(l1, R), wigner_d(l2, R)), wigner_d(l3, R)) - np.eye((2 * l1 + 1) * (2 * l2 + 1) * (2 * l3 + 1))
        M = M + K.T @ K
    w, V = np.linalg.eigh(M)
    c = V[:, 0]; c = c * np.sign(c[np.argmax(np.abs(c) > 1e-6)])
    c[np.abs(c) < 1e-10] = 0
    return c.reshape(2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1)


# ================================================================================ 6. automatic differentiation
class Tensor:
    """A NumPy array that records how it was computed.  Every backward rule is itself written with Tensor operations, so
    gradients can be differentiated again: this is what training on forces (gradients of the energy) needs."""
    __array_priority__ = 100

    def __init__(self, data, parents=(), back=None):
        self.data = np.asarray(data, dtype=float)
        self.parents, self.back = parents, back

    shape = property(lambda self: self.data.shape)
    T = property(lambda self: self.transpose())

    def __add__(self, o):
        o = wrap(o)
        return Tensor(self.data + o.data, (self, o), lambda g: (unbroadcast(g, self.shape), unbroadcast(g, o.shape)))

    def __mul__(self, o):
        o = wrap(o)
        return Tensor(self.data * o.data, (self, o), lambda g: (unbroadcast(g * o, self.shape), unbroadcast(g * self, o.shape)))

    def __pow__(self, k):
        return Tensor(self.data ** k, (self,), lambda g: (g * (k * self ** (k - 1)),))

    def __matmul__(self, o):
        o = wrap(o)
        return Tensor(self.data @ o.data, (self, o), lambda g: (g @ o.T, self.T @ g))

    __radd__ = __add__
    __rmul__ = __mul__

    def __neg__(self): return self * -1.0
    def __sub__(self, o): return self + (-wrap(o))
    def __rsub__(self, o): return wrap(o) + (-self)
    def __truediv__(self, o): return self * wrap(o) ** -1.0
    def __rtruediv__(self, o): return wrap(o) * self ** -1.0

    def transpose(self):
        return Tensor(self.data.T, (self,), lambda g: (g.transpose(),))

    def reshape(self, *sh):
        old = self.shape
        return Tensor(self.data.reshape(*sh), (self,), lambda g: (g.reshape(old),))

    def sum(self, axis=None, keepdims=False):
        out = self.data.sum(axis=axis, keepdims=keepdims)
        kd = self.data.sum(axis=axis, keepdims=True).shape
        return Tensor(out, (self,), lambda g: (g.reshape(kd) * np.ones(self.shape),))

    def exp(self):
        out = Tensor(np.exp(self.data), (self,)); out.back = lambda g: (g * out,)
        return out

    def tanh(self):
        out = Tensor(np.tanh(self.data), (self,)); out.back = lambda g: (g * (1.0 - out * out),)
        return out

    def sin(self): return Tensor(np.sin(self.data), (self,), lambda g: (g * self.cos(),))
    def cos(self): return Tensor(np.cos(self.data), (self,), lambda g: (g * (-self.sin()),))
    def silu(self): return self * (0.5 * (1.0 + (0.5 * self).tanh()))      # x * sigmoid(x)

    def take(self, idx):
        """Rows self[idx]; the adjoint is index_add."""
        n = self.shape[0]
        return Tensor(self.data[idx], (self,), lambda g: (g.index_add(idx, n),))

    def index_add(self, idx, n):
        """Sum rows into n bins (sum over neighbours); the adjoint is take."""
        return Tensor(scatter(idx, self.data, n), (self,), lambda g: (g.take(idx),))


def wrap(x):
    return x if isinstance(x, Tensor) else Tensor(x)


def unbroadcast(g, shape):
    if g.shape == shape:
        return g
    extra = len(g.shape) - len(shape)
    ax = tuple(range(extra)) + tuple(k + extra for k, s in enumerate(shape) if s == 1 and g.shape[k + extra] != 1)
    return g.sum(axis=ax, keepdims=True).reshape(shape) if ax else g.reshape(shape)


def grad(out, inputs):
    """Gradients of the scalar Tensor `out` with respect to each Tensor in `inputs`; the results are Tensors again."""
    order, seen, stack = [], set(), [(out, False)]
    while stack:                                                       # iterative depth-first topological sort
        t, done = stack.pop()
        if done:
            order.append(t); continue
        if id(t) in seen:
            continue
        seen.add(id(t)); stack.append((t, True))
        stack.extend((p, False) for p in t.parents if id(p) not in seen)
    # only follow branches that reach an input
    need = {id(x) for x in inputs}
    for t in order:
        if any(id(p) in need for p in t.parents):
            need.add(id(t))
    G = {id(out): Tensor(np.ones(out.shape))}
    for t in reversed(order):
        if id(t) not in G or t.back is None or id(t) not in need:
            continue
        for p, gp in zip(t.parents, t.back(G[id(t)])):
            if id(p) in need:
                G[id(p)] = gp if id(p) not in G else G[id(p)] + gp
    return [G.get(id(x), Tensor(np.zeros(x.shape))) for x in inputs]


class Adam:
    def __init__(self, params, lr=1e-2, b1=0.9, b2=0.999):
        self.p, self.lr, self.b1, self.b2, self.t = params, lr, b1, b2, 0
        self.m = [np.zeros(x.shape) for x in params]; self.v = [np.zeros(x.shape) for x in params]

    def step(self, grads, lr=None):
        self.t += 1
        for k, (p, g) in enumerate(zip(self.p, grads)):
            g = g.data
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh, vh = self.m[k] / (1 - self.b1 ** self.t), self.v[k] / (1 - self.b2 ** self.t)
            p.data = p.data - (lr or self.lr) * mh / (np.sqrt(vh) + 1e-8)


# ================================================================================ 7. molecular dynamics and lattice dynamics
def velocities(s, T, seed=0):
    v = np.random.default_rng(seed).standard_normal(s.pos.shape) * np.sqrt(KB * T * ACC / s.mass)[:, None]
    return v - (s.mass[:, None] * v).sum(0) / s.mass.sum()


def kinetic(s, v):
    return 0.5 * np.sum(s.mass[:, None] * v ** 2) / ACC


def verlet(s, pot, v, dt, steps, gamma=0.0, T=0.0, seed=0):
    """Velocity Verlet (gamma = 0: NVE) or BAOAB Langevin (NVT).  Returns the final system, v and a log (E_pot, E_kin)."""
    rng = np.random.default_rng(seed)
    s, v = s.copy(), v.copy()
    F = pot.compute(s)[1]; log = []
    m = s.mass[:, None]
    c1 = np.exp(-gamma * dt); c2 = np.sqrt((1 - c1 ** 2) * KB * T * ACC / m)
    for _ in range(steps):
        v += 0.5 * dt * ACC * F / m
        if gamma > 0:
            s.pos += 0.5 * dt * v
            v = c1 * v + c2 * rng.standard_normal(v.shape)
            s.pos += 0.5 * dt * v
        else:
            s.pos += dt * v
        E, F = pot.compute(s)[:2]
        v += 0.5 * dt * ACC * F / m
        log.append((E, kinetic(s, v)))
    return s, v, np.array(log)


def force_constants(prim, pot, n, h=0.01):
    """Phi[a, alpha, b_super, beta] from central differences of forces when atom a of the first cell is displaced."""
    sc = supercell(prim, n)
    Phi = np.zeros((len(prim), 3, len(sc), 3))
    for a in range(len(prim)):
        for c in range(3):
            p = sc.pos.copy(); p[a, c] += h; Fp = pot.compute(sc.copy(pos=p))[1]
            p[a, c] -= 2 * h; Phi[a, c] = -(Fp - pot.compute(sc.copy(pos=p))[1]) / (2 * h)
    return sc, Phi


def phonon_bands(prim, pot, n, qpts, h=0.01, asr=True, fc=None):
    """Phonon frequencies (THz, imaginary modes negative) at Cartesian q points (1/Angstrom, including 2 pi)."""
    sc, Phi = force_constants(prim, pot, n, h) if fc is None else fc
    Phi = Phi.copy(); N, na = len(sc), len(prim)
    if asr:                                                            # acoustic sum rule: a rigid shift gives no force
        for a in range(na):
            Phi[a, :, a, :] -= Phi[a].sum(1)
    cells = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                      if all(p or m == 0 for p, m in zip(sc.pbc, (i, j, k)))]) @ sc.cell
    sub = np.tile(np.arange(na), N // na)
    out = []
    for q in np.atleast_2d(qpts):
        Dm = np.zeros((3 * na, 3 * na), complex)
        for a in range(na):
            R = sc.pos[None] - prim.pos[a] + cells[:, None, :]          # all images; share the force among the nearest
            L = np.linalg.norm(R, axis=2); near = L < L.min(0) + 1e-5
            ph = (np.exp(1j * R @ q) * near).sum(0) / near.sum(0)
            for b in range(na):
                m = sub == b
                Dm[3 * a:3 * a + 3, 3 * b:3 * b + 3] = np.einsum("s,csd->cd", ph[m], Phi[a][:, m]) / np.sqrt(prim.mass[a] * prim.mass[b])
        w2 = np.linalg.eigvalsh((Dm + Dm.conj().T) / 2)
        out.append(np.sign(w2) * np.sqrt(np.abs(w2)) * THZ)
    return np.array(out)


def relax(s, pot, steps=300, ftol=1e-3, dmax=0.1):
    """FIRE structural relaxation at fixed cell."""
    s = s.copy(); v = np.zeros_like(s.pos); dt, al, npos = 0.05, 0.1, 0
    E, F = pot.compute(s)[:2]
    for _ in range(steps):
        if np.abs(F).max() < ftol:
            break
        if np.sum(F * v) > 0:
            v = (1 - al) * v + al * F * np.linalg.norm(v) / np.linalg.norm(F); npos += 1
            if npos > 5:
                dt, al = min(dt * 1.1, 0.3), al * 0.99
        else:
            v[:] = 0; dt *= 0.5; al = 0.1; npos = 0
        v += dt * F
        dx = dt * v; m = np.abs(dx).max()
        s.pos += dx * min(1, dmax / (m + 1e-300))
        E, F = pot.compute(s)[:2]
    return s, E


def stress(s, pot, h=1e-4):
    """Stress tensor dE/d(strain) / V in eV/A^3 by central differences of the energy (valid for any potential)."""
    V = abs(np.linalg.det(s.cell)); S = np.zeros((3, 3))
    for a in range(3):
        for b in range(a, 3):
            e = np.zeros((3, 3)); e[a, b] += h / 2; e[b, a] += h / 2
            S[a, b] = S[b, a] = (pot.energy(s.strained(e)) - pot.energy(s.strained(-e))) / (2 * h * V)
    return S
