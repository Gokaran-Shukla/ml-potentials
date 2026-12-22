"""Question bank: hand-written questions (content/bank/NN.txt) plus calculation questions whose answers are computed here.

build.py calls bank_markdown(module_number, how_many_quizzes_exist) and gets Markdown that brings the module to TARGET quizzes.
Text format, one question per line:  S|M ;; question ;; *right ;; wrong ;; ... ;; >explanation      (* marks correct options)
"""
from __future__ import annotations

import math
import random
from math import comb, cos, exp, pi, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = 100
KB = 8.617333e-5
F: dict[int, list] = {}


def fam(mod):
    def deco(f):
        F.setdefault(mod, []).append(f)
        return f
    return deco


def fmt(v):
    if isinstance(v, str):
        return v
    if isinstance(v, int) or (abs(v) >= 1000 and abs(v - round(v)) < 1e-9):
        return f"{int(round(v)):,}".replace(",", " ")
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
        m, e = f"{v:.2e}".split("e")
        return f"{m} × 10" + str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{v:.3g}" if abs(v) < 100 else f"{v:.0f}" if abs(v) >= 1000 else f"{v:.4g}"


# Each family: r is a random.Random; returns (question, value, unit, wrong values, explanation)
# ---------------------------------------------------------------- 01
@fam(1)
def _(r):
    n = r.randint(12, 300); return f"A DFT calculation on {n} atoms gives how many force components?", 3 * n, "", [n, 6 * n, 3 * n + 1], "Three Cartesian components per atom."
@fam(1)
def _(r):
    d, l = r.choice([1, 2, 3, 5]), r.choice([.1, .2, .25, .4, .5]); return f"An energy error of amplitude {d} meV varies on a length ℓ = {l} Å. Estimate the force error δ/ℓ.", d / l, "meV/Å", [d * l, d / l ** 2, d], "One derivative divides by ℓ."
@fam(1)
def _(r):
    d, l = r.choice([1, 2, 4]), r.choice([.1, .2, .5]); return f"With an energy error of {d} meV on a length of {l} Å, the force-constant error δ/ℓ² is about", d / l ** 2, "meV/Å²", [d / l, d * l ** 2, d / l ** 3], "Two derivatives divide by ℓ²."
@fam(1)
def _(r):
    s, lz = r.choice([2, 5, 8, 12]), r.choice([18, 20, 25, 30]); return f"A slab code prints an in-plane stress of {s} kbar with L_z = {lz} Å. The 2D stress is", s * .1 * lz * .1, "N/m", [s * lz, s * .1 / lz, s * .1 * lz], "1 kbar = 0.1 GPa and 1 GPa·Å = 0.1 N/m, so σ₂D = 0.1·s·0.1·L_z."
@fam(1)
def _(r):
    D, a = r.choice([1.5, 2, 3, 4, 6]), r.choice([1.2, 1.5, 1.8, 2]); return f"A Morse bond has D = {D} eV and a = {a} Å⁻¹. Its harmonic force constant is", 2 * D * a * a, "eV/Å²", [D * a * a, 2 * D * a, D * a], "k = 2Da²."
@fam(1)
def _(r):
    s = r.choice([2.5, 2.8, 3.0, 3.4, 3.6]); return f"The Lennard-Jones minimum for σ = {s} Å lies at", 2 ** (1 / 6) * s, "Å", [s, 2 * s, s * 2 ** (1 / 12)], "r_min = 2^(1/6) σ = 1.1225 σ."
@fam(1)
def _(r):
    c, d = r.randint(90, 220), r.randint(30, 120); return f"A cubic crystal has C₁₁ = {c + d} GPa and C₁₂ = {c} GPa. Its bulk modulus is", (c + d + 2 * c) / 3, "GPa", [(c + d + c) / 2, (d) / 2, (c + d + c) / 3], "B = (C₁₁ + 2C₁₂)/3."
@fam(1)
def _(r):
    Z1, Z2 = r.choice([(12, 9), (12, 4), (8, 4), (12, 6), (12, 11)]); return f"In a √Z bonding model, the cohesive energy with coordination {Z2} relative to coordination {Z1} is", sqrt(Z2 / Z1), "", [Z2 / Z1, (Z2 / Z1) ** 2, sqrt(Z1 / Z2)], "E ∝ √Z."
@fam(1)
def _(r):
    m1, m2, n = r.choice([(12, 13, "¹²C → ¹³C"), (28, 30, "²⁸Si → ³⁰Si"), (1, 2, "H → D"), (6, 7, "⁶Li → ⁷Li"), (10, 11, "¹⁰B → ¹¹B")]); return f"Isotope substitution {n} multiplies harmonic frequencies by", sqrt(m1 / m2), "", [m1 / m2, sqrt(m2 / m1), (m1 / m2) ** 2], "ω ∝ M^(−1/2) at a fixed energy surface."
@fam(1)
def _(r):
    n = r.randint(4, 40); return f"How many internal degrees of freedom has a non-linear molecule of {n} atoms?", 3 * n - 6, "", [3 * n, 3 * n - 3, 3 * n - 5], "Three translations and three rotations are removed."


# ---------------------------------------------------------------- 02
@fam(2)
def _(r):
    n = r.randint(10, 80); return f"An atom has {n} neighbours. How many unordered neighbour pairs (angles) are there?", comb(n, 2), "", [n * n, n * (n - 1), 2 * n], "n(n − 1)/2."
@fam(2)
def _(r):
    n = r.randint(10, 60); return f"An atom has {n} neighbours. How many unordered triples (four-body terms)?", comb(n, 3), "", [comb(n, 2), n ** 3, n * (n - 1) * (n - 2)], "n(n−1)(n−2)/6."
@fam(2)
def _(r):
    rc, rho, nm = r.choice([4, 5, 6, 7]), *r.choice([(.05, "silicon, 0.050 atoms/Å³"), (.085, "copper, 0.085 atoms/Å³"), (.176, "diamond, 0.176 atoms/Å³")]); return f"Estimate the number of neighbours within {rc} Å in {nm}.", 4 / 3 * pi * rc ** 3 * rho, "", [pi * rc ** 2 * rho, 4 * pi * rc ** 2 * rho, 4 / 3 * pi * rc ** 3 * rho / 4], "n = (4/3)π r_c³ ρ."
@fam(2)
def _(r):
    rc = r.choice([4, 5, 6, 7, 8]); return f"Graphene has 0.382 atoms/Å². Estimate the neighbours within {rc} Å.", pi * rc * rc * .382, "", [4 / 3 * pi * rc ** 3 * .382, 2 * pi * rc * .382, pi * rc * rc * .382 / 2], "n = π r_c² ρ₂D."
@fam(2)
def _(r):
    a, b = r.choice([(4, 5), (5, 6), (6, 8), (5, 7), (4, 6)]); return f"Increasing the cutoff from {a} to {b} Å multiplies the pair count in bulk by", (b / a) ** 3, "", [(b / a) ** 2, b / a, (b / a) ** 6], "Cubic in r_c."
@fam(2)
def _(r):
    a, b = r.choice([(4, 5), (5, 6), (6, 8), (5, 7), (4, 6)]); return f"In bulk, going from {a} to {b} Å multiplies the number of explicit triplets (n² law) by about", (b / a) ** 6, "", [(b / a) ** 3, (b / a) ** 4, (b / a) ** 2], "Triplets scale as n² ∝ r_c⁶."
@fam(2)
def _(r):
    rc, x = r.choice([4, 5, 6]), r.choice([.25, .5, .75]); return f"The cosine cutoff with r_c = {rc} Å at r = {rc * x:g} Å equals", .5 * (1 + cos(pi * x)), "", [1 - x, cos(pi * x / 2), .5 * (1 + cos(pi * x)) ** 2 if x != .5 else .25], "f = [1 + cos(π r/r_c)]/2."
@fam(2)
def _(r):
    rc = r.choice([3, 4, 5, 6, 8]); return f"By how much does the second derivative of the cosine cutoff jump at r_c = {rc} Å?", pi ** 2 / (2 * rc ** 2), "Å⁻²", [pi / (2 * rc), pi ** 2 / rc ** 2, pi ** 2 / (2 * rc)], "f″(r_c) = π²/(2r_c²) from inside, 0 outside."
@fam(2)
def _(r):
    p = r.choice([3, 4, 5, 6, 8]); return f"In the polynomial envelope with p = {p}, the coefficient of x^p is", -(p + 1) * (p + 2) // 2, "", [p * (p + 2), -p * (p + 1) // 2, -(p + 1)], "a = −(p+1)(p+2)/2."
@fam(2)
def _(r):
    a, g, rc = r.choice([2.46, 3.16, 3.19]), 60, r.choice([5, 6, 8]); return f"A hexagonal primitive cell has a = {a} Å (60° between vectors). The distance between opposite in-plane cell faces is", a * sqrt(3) / 2, "Å", [a, a / 2, a * sqrt(3)], "h = a sin 60°, the number that decides how many images are needed."
@fam(2)
def _(r):
    n = r.randint(3, 8); return f"Including all orders, how many non-empty neighbour subsets does an atom with {n} neighbours have in the many-body expansion?", 2 ** n - 1, "", [2 ** n, n * n, comb(n, 2)], "Sum of binomials: 2ⁿ − 1."


# ---------------------------------------------------------------- 03
@fam(3)
def _(r):
    a, b = r.choice([10, 20, 40]), r.choice([50, 80, 100, 200]); return f"Assumed force errors are {a} meV/Å for crystals and {b} meV/Å for liquids. The ratio of their weights (crystal/liquid) is", (b / a) ** 2, "", [b / a, (a / b) ** 2, sqrt(b / a)], "Weights are 1/σ²."
@fam(3)
def _(r):
    a, b, n = r.choice([200, 400, 600, 900]), r.choice([.25, .3, .4, .5]), r.choice([100, 400, 1600, 10000]); return f"A learning curve is {a}·n^(−{b}) meV/Å. The error with n = {n} is", a * n ** -b, "meV/Å", [a / n ** (b / 2), a * n ** (-2 * b), a / (b * sqrt(n))], "Insert n in the power law."
@fam(3)
def _(r):
    b, f = r.choice([.25, .5, .2, 1 / 3]), r.choice([2, 3]); return f"With a learning-curve exponent b = {b:.3g}, reducing the error by a factor {f} needs how many times more data?", f ** (1 / b), "×", [f / b, f ** (2 * b), f * f if abs(b - .5) > 1e-9 else f], "n ∝ ε^(−1/b)."
@fam(3)
def _(r):
    s, l = r.choice([.01, .1, 1, 3]), r.choice([.01, .1, 1]); return f"Ridge regression with singular value σ = {s} and λ = {l}: the shrinkage factor σ²/(σ² + λ) is", s * s / (s * s + l), "", [s / (s + l), l / (s * s + l), s * s / (s * s + l * l) if l != 1 else s / (s * s + l)], "Small σ²/λ means the prior dominates."
@fam(3)
def _(r):
    n, k = r.choice([50, 64, 100, 128]), r.choice([10, 50, 200, 500]); return f"{k} structures of {n} atoms provide how many scalar labels (energies and forces)?", k * (3 * n + 1), "", [k * n, k * 3 * n, 3 * n + k], "1 + 3N per structure."
@fam(3)
def _(r):
    i, h, h2 = r.choice([20, 30, 50]), r.choice([16, 32]), r.choice([16, 32]); return f"A network with {i} inputs, hidden layers of {h} and {h2} nodes and one output has how many parameters (with biases)?", i * h + h + h * h2 + h2 + h2 + 1, "", [i * h + h * h2 + h2, i * h * h2, (i + h + h2 + 1)], "Weights plus one bias per node."
@fam(3)
def _(r):
    b, t = r.choice([.9, .99, .999]), r.choice([1, 2, 5, 10]); return f"Adam's bias-correction factor 1 − β^t for β = {b} at step {t} is", 1 - b ** t, "", [b ** t, 1 - b, t * b], "For small t it is far from 1."
@fam(3)
def _(r):
    l = r.choice([2, 5, 20, 50, 100]); return f"Gradient descent on a quadratic with largest curvature {l} is stable for learning rates below", 2 / l, "", [1 / l ** 2, l / 2, 2 * l], "η < 2/λ_max."
@fam(3)
def _(r):
    e = [r.choice([1, 2, 3, 4, 6]) for _ in range(3)]; v = sqrt(sum(x * x for x in e) / 3); return f"Three errors are {e[0]}, −{e[1]} and {e[2]} meV. The RMSE is", v, "meV", [sum(e) / 3 if len(set(e)) > 1 else v / 2, abs(e[0] - e[1] + e[2]) / 3 + .01, v * sqrt(3)], "Root of the mean square."
@fam(3)
def _(r):
    c = r.choice([10, 100, 1000, 10000]); return f"A design matrix has condition number {c}. The normal matrix AᵀA has condition number", c * c, "", [c, 2 * c, int(sqrt(c)) + 1], "It is squared."
@fam(3)
def _(r):
    n = r.choice([64, 100, 216, 512]); return f"How many forward-mode passes would be needed for all forces on {n} atoms?", 3 * n, "", [1, n, 9 * n], "One per coordinate; reverse mode needs one."


# ---------------------------------------------------------------- 04
@fam(4)
def _(r):
    N, a, b = r.randint(2, 6), r.choice([6, 8, 10]), r.choice([8, 12, 16]); return f"With {N} elements, {a} radial functions per element and {b} angular functions per element pair, the descriptor length is", N * a + b * N * (N + 1) // 2, "", [N * a + b * N * N, (a + b) * N, N * a + b * N], "Na + bN(N+1)/2."
@fam(4)
def _(r):
    z = r.choice([1, 2, 4, 8, 16, 32]); return f"The angular width √(2/ζ) of a symmetry function with ζ = {z} is", math.degrees(sqrt(2 / z)), "degrees", [math.degrees(2 / z) if z != 2 else 90, math.degrees(sqrt(2 / z)) / 2, 180 / z if z != 2 else 45], "Gaussian approximation of (1 + cos θ)^ζ."
@fam(4)
def _(r):
    z = r.choice([1, 2, 3, 4]); t = r.choice([60, 90, 120]); v = 2 ** (1 - z) * (1 + cos(math.radians(t))) ** z; return f"Evaluate 2^(1−ζ)(1 + cos θ)^ζ for ζ = {z}, θ = {t}°.", v, "", [2 ** (1 - z) * (1 - cos(math.radians(t))) ** z if t != 90 else v * 3, (1 + cos(math.radians(t))) ** z * 2 if z > 0 else 0, v / 2], "Insert the cosine."
@fam(4)
def _(r):
    e, d = r.choice([1, 2, 4]), r.choice([.2, .3, .5, .7]); return f"A Gaussian exp[−η(r − R_s)²] with η = {e} Å⁻² at |r − R_s| = {d} Å equals", exp(-e * d * d), "", [exp(-e * d) if d != 1 else .1, exp(-e * d * d / 2), 1 - e * d * d if e * d * d < .9 else .05], "Note that there is no factor 1/2 in this convention."
@fam(4)
def _(r):
    i, h, h2 = r.choice([24, 30, 40, 70]), r.choice([10, 15, 20]), r.choice([10, 15, 20]); return f"An atomic network {i}–{h}–{h2}–1 with biases has how many parameters?", (i + 1) * h + (h + 1) * h2 + h2 + 1, "", [i * h + h * h2 + h2, i * h * h2, (i + 1) * h + h2], "(inputs + 1) × nodes for each layer."
@fam(4)
def _(r):
    c = r.choice([.25, .3, .4, .5]); return f"Radial centres are spaced by Δ = {c} Å with η = 1/(2Δ²). Then η is", 1 / (2 * c * c), "Å⁻²", [1 / (c * c), 2 * c * c, 1 / (2 * c)], "The width equals the spacing."
@fam(4)
def _(r):
    x = r.choice([.2, .5, 1., 1.5, 2.]); return f"For φ = tanh, the derivative φ′ at z = {x} is", 1 - math.tanh(x) ** 2, "", [math.tanh(x), 1 - math.tanh(x), math.tanh(x) ** 2 + .001], "φ′ = 1 − tanh² z."
@fam(4)
def _(r):
    x = r.choice([.2, .5, 1., 1.5, 2.]); t = math.tanh(x); return f"For φ = tanh, the second derivative φ″ at z = {x} is", -2 * t * (1 - t * t), "", [2 * t * (1 - t * t), 1 - t * t, -2 * t], "φ″ = −2 tanh z (1 − tanh² z), needed for force training."
@fam(4)
def _(r):
    n, nb, k = r.choice([64, 128, 216]), r.choice([30, 40, 50]), r.choice([40, 60, 100]); return f"Storing ∂G/∂r for {n} atoms, {nb} neighbours, {k} features in double precision needs about", n * nb * k * 3 * 8 / 1e6, "MB", [n * nb * k * 8 / 1e6, n * k * 24 / 1e6, n * n * k * 24 / 1e6], "atoms × neighbours × features × 3 × 8 bytes."
@fam(4)
def _(r):
    N = r.randint(2, 9); return f"How many unordered element pairs (including equal ones) exist for {N} elements?", N * (N + 1) // 2, "", [N * N, N * (N - 1) // 2 if N > 2 else 5, 2 * N if N != 3 else 7], "N(N+1)/2."


# ---------------------------------------------------------------- 05
@fam(5)
def _(r):
    l, d = r.choice([.3, .5, .8, 1.]), r.choice([.3, .5, .8, 1.]); return f"The squared-exponential kernel with ℓ = {l} at distance {d} (unit amplitude) is", exp(-d * d / 2 / l / l), "", [exp(-d * d / l / l), exp(-d / l), exp(-d / 2 / l) + .001], "exp(−d²/2ℓ²)."
@fam(5)
def _(r):
    k, s = r.choice([.3, .5, .8, .9, .95]), r.choice([0, .1, .2, .5]); return f"One observation, unit prior variance, noise σ = {s}, covariance k = {k} to the test point. The posterior variance is", 1 - k * k / (1 + s * s), "", [1 - k, k * k / (1 + s * s), 1 - k / (1 + s * s) if s else 1 - k ** 3], "1 − k²/(1 + σ²)."
@fam(5)
def _(r):
    k, s, y = r.choice([.3, .5, .8, .9]), r.choice([.1, .2, .5, 1]), r.choice([1., 2., -1.5, 3.]); return f"One label y = {y:g}, unit prior variance, noise σ = {s}, covariance k = {k}. The posterior mean is", k * y / (1 + s * s), "", [k * y * (1 + s * s), y * (1 - k), k * k * y / (1 + s * s)], "k y/(1 + σ²)."
@fam(5)
def _(r):
    n, l = r.choice([4, 6, 8, 10, 12]), r.choice([3, 4, 6, 8]); return f"Length of the one-element power spectrum (n ≤ n′) for n_max = {n}, l_max = {l}", n * (n + 1) // 2 * (l + 1), "", [n * n * (l + 1), n * (l + 1), n * (n + 1) // 2 * l], "n(n+1)/2 · (l_max + 1)."
@fam(5)
def _(r):
    n, l, S = r.choice([4, 6, 8]), r.choice([3, 4, 6]), r.choice([2, 3, 4]); K = n * S; return f"Power-spectrum length for {S} neighbour species, n_max = {n}, l_max = {l} (symmetric pairs)", K * (K + 1) // 2 * (l + 1), "", [n * (n + 1) // 2 * (l + 1) * S, K * K * (l + 1), n * (n + 1) // 2 * (l + 1) * S * (S + 1) // 2 + 1], "Replace n by the combined index (species, n)."
@fam(5)
def _(r):
    c, z = r.choice([.9, .95, .98, .99]), r.choice([2, 3, 4]); return f"A normalised SOAP similarity of {c} raised to ζ = {z} becomes", c ** z, "", [c * z / 4, c ** (1 / z), 1 - z * (1 - c) * 2], "Differences are magnified about ζ-fold."
@fam(5)
def _(r):
    n = r.choice([2, 3, 4, 10]); return f"Exact GP training scales as n³. With {n} times more labels it takes how many times longer?", n ** 3, "×", [n, n * n if n != 2 else 5, 3 * n if n not in (3,) else 10], "Cubic."
@fam(5)
def _(r):
    s, n = r.choice([.02, .05, .1]), r.choice([50, 100, 200]); return f"{n} structures of 64 atoms, energies and forces: the full covariance matrix has which dimension?", n * 193, "", [n * 64, n * 192, n * 65], "1 + 3·64 = 193 labels each."
@fam(5)
def _(r):
    x = r.choice([0, .5, 1., -.5, -1 / 3]); return f"The Legendre polynomial P₂({x:.3g}) equals", (3 * x * x - 1) / 2, "", [x * x + .011, (3 * x * x + 1) / 2, (1 - x * x) + .013], "P₂ = (3x² − 1)/2."
@fam(5)
def _(r):
    l = r.choice([.2, .4, .5, 1.]); return f"For k = exp(−r²/2ℓ²) with ℓ = {l} Å, the prior variance of the derivative (∂∂′k at r = 0) is", 1 / l ** 2, "Å⁻²", [1 / l if l != 1 else 2, l * l if l != 1 else .5, 2 / l ** 2], "1/ℓ²."


# ---------------------------------------------------------------- 06
@fam(6)
def _(r):
    M, N = r.choice([200, 500, 1000]), r.choice([9, 12, 21]); return f"The GDML kernel matrix for {M} geometries of a {N}-atom molecule has dimension", 3 * N * M, "", [M, N * M, 9 * N * M], "3N per geometry."
@fam(6)
def _(r):
    M, N = r.choice([200, 500, 1000]), r.choice([9, 12, 21]); d = 3 * N * M; return f"Memory of the dense GDML matrix (double precision) for {M} geometries of {N} atoms:", d * d * 8 / 1e9, "GB", [M * M * 8 / 1e6, d * 8 / 1e6, d * d / 1e9], "(3NM)² × 8 bytes."
@fam(6)
def _(r):
    n = r.choice([5, 9, 12, 21, 30]); return f"A global inverse-distance descriptor for {n} atoms has how many entries?", n * (n - 1) // 2, "", [3 * n, n * n, 3 * n - 6 if n != 5 else 16], "One per pair."
@fam(6)
def _(r):
    sv, sw = r.choice([.01, .05, .1]), r.choice([.5, 1, 2]); return f"Bayesian linear regression with σ_v = {sv} and σ_w = {sw} equals ridge regression with λ =", (sv / sw) ** 2, "", [sv / sw, (sw / sv) ** 2, sv * sw + 1e-4], "λ = σ_v²/σ_w²."
@fam(6)
def _(r):
    L = [r.choice([.1, 1, 10, 100]) for _ in range(3)]; s = r.choice([1, 1, 2]); g = sum(x / (x + 1 / s ** 2) for x in L); return f"Eigenvalues of ΦᵀΦ/σ_v² are {L[0]:g}, {L[1]:g}, {L[2]:g} and σ_w = {s}. The effective number of parameters γ is", g, "", [3 - g if abs(3 - 2 * g) > .02 else 3.2, 3.0 if g < 2.97 else 2.5, g / 3], "γ = Σ λ/(λ + 1/σ_w²)."
@fam(6)
def _(r):
    n, dft, ml = r.choice([20000, 50000, 100000]), r.choice([.01, .02, .05]), 0; s = 1 / dft; return f"In an on-the-fly run {100 * dft:g} % of steps need DFT, and force-field steps cost nothing in comparison. The speed-up is about", s, "×", [100 - 100 * dft, s * s, s / 2], "1 divided by the DFT fraction."
@fam(6)
def _(r):
    n, dft, t = r.choice([10000, 20000, 50000]), r.choice([.01, .02, .04]), r.choice([1, 2, 3]); return f"{n} MD steps, {100 * dft:g} % with DFT at {t} min each: the total DFT time is", n * dft * t / 60, "h", [n * t / 60, n * dft * t, n * dft * t / 24], "Only the DFT fraction counts."
@fam(6)
def _(r):
    l = r.choice([.5, 1., 2.]); x = r.choice([.5, 1.]); return f"For κ = exp(−r²/2ℓ²) with ℓ = {l}, the 1D force–force covariance (1/ℓ² − r²/ℓ⁴)κ at r = {x} is", (1 / l ** 2 - x * x / l ** 4) * exp(-x * x / 2 / l / l), "", [exp(-x * x / 2 / l / l) / l ** 2 + .001, (1 / l ** 2 + x * x / l ** 4) * exp(-x * x / 2 / l / l), x / l ** 2 * exp(-x * x / 2 / l / l) + .002], "It vanishes at r = ℓ and is negative beyond."
@fam(6)
def _(r):
    n, g, R = r.choice([60, 100, 200]), r.choice([8, 12, 20]), r.choice([.1, .2, .5]); return f"{n} labels, γ = {g} effective parameters, residual sum of squares {R}. The noise estimate σ_v is", sqrt(R / (n - g)), "", [R / (n - g), sqrt(R / g), sqrt(R) / (n - g)], "σ_v² = |residual|²/(N − γ)."
@fam(6)
def _(r):
    p, t = r.choice([1, 1.5, 2]), r.choice([10, 20, 30, 50]); return f"With POTIM = {p} fs, a {t} ps training run needs NSW =", int(round(t * 1000 / p)), "", [int(t * 100 / p), int(t * 1000 * p) if p != 1 else t * 500, int(t * 10000 / p)], "1 ps = 1000 fs."


# ---------------------------------------------------------------- 07
@fam(7)
def _(r):
    K = r.choice([14, 30, 55, 91]); return f"Quadratic SNAP with {K} bispectrum components has how many coefficients (linear + quadratic, no constant)?", K + K * (K + 1) // 2, "", [K * K, 2 * K, K * (K + 1) // 2], "K + K(K+1)/2."
@fam(7)
def _(r):
    m, v = r.randint(0, 3), r.randint(0, 4); return f"The MTP level of a single moment M_(μ={m}, ν={v}) is (2 + 4μ + ν)", 2 + 4 * m + v, "", [4 * m + v + 1, 2 + m + 4 * v + (1 if m == v else 0), 2 + 4 * (m + v) + 3], "lev = 2 + 4μ + ν."
@fam(7)
def _(r):
    a, b = (r.randint(0, 2), r.randint(1, 3)), (r.randint(0, 2), r.randint(1, 3)); L = 4 + 4 * (a[0] + b[0]) + a[1] + b[1]; return f"The level of the product M_({a[0]},{a[1]}) with M_({b[0]},{b[1]}) is", L, "", [L - 2, L + 4, L // 2 + 1], "Levels add: Σ(2 + 4μ + ν)."
@fam(7)
def _(r):
    n = r.randint(1, 6); return f"How many Cartesian components has the moment tensor of rank ν = {n} (without using symmetry)?", 3 ** n, "", [n ** 3 if n not in (1, 3) else 28, 2 * n + 1 if n != 1 else 5, (n + 1) * (n + 2) // 2 if n not in (1,) else 6], "3^ν."
@fam(7)
def _(r):
    n = r.randint(2, 7); return f"How many independent components has a fully symmetric Cartesian tensor of rank {n}?", (n + 1) * (n + 2) // 2, "", [3 ** n, 2 * n + 1, n * (n + 1) // 2 + (1 if n == 1 else 0)], "(ν+1)(ν+2)/2."
@fam(7)
def _(r):
    k = r.choice([15, 20, 25, 30]); return f"A uniform cubic B-spline expansion on {k} intervals has how many basis functions?", k + 3, "", [k, 4 * k, k - 1], "Number of intervals plus the degree."
@fam(7)
def _(r):
    a, b, k = 1.5, r.choice([5.5, 6.5, 7.5]), r.choice([20, 25, 40]); return f"Knots divide the range {a}–{b} Å into {k} intervals. The knot spacing is", (b - a) / k, "Å", [b / k, (b - a) / (k + 3), (b - a) / k * 4], "Range divided by intervals."
@fam(7)
def _(r):
    rr = r.choice([1.2, 1.5, 2., 2.5]); rc = r.choice([4, 5, 6]); t = r.choice([.99363]); th = t * pi * rr / rc; return f"SNAP maps r to θ₀ = 0.99363·π·r/r_c. For r = {rr} Å and r_c = {rc} Å, θ₀ is", math.degrees(th), "degrees", [math.degrees(th) / 2, math.degrees(th) * 2, 180 - math.degrees(th) + .7], "Linear in r."
@fam(7)
def _(r):
    n, d = r.choice([40, 60, 80]), r.choice([2, 3, 4]); return f"With n = {n} neighbours, an explicit sum over ordered {d}-tuples has n^{d} terms; the moment form needs about {d}·n. The ratio is", n ** d / (d * n), "", [n ** d / n if d != 1 else 2, n ** (d - 2) if d > 2 else n / 4, d * n], "n^(d−1)/d."
@fam(7)
def _(r):
    x = r.choice([.3, .5, .7, -.4]); return f"The Chebyshev polynomial T₃({x}) equals", 4 * x ** 3 - 3 * x, "", [(5 * x ** 3 - 3 * x) / 2, 2 * x * x - 1, 4 * x ** 3 + 3 * x], "T₃ = 4x³ − 3x."


# ---------------------------------------------------------------- 08
@fam(8)
def _(r):
    n, l = r.choice([4, 5, 6, 8]), r.choice([2, 3, 4, 5]); return f"How many atomic-base functions A_nlm are there for {n} radial functions and l ≤ {l}?", n * (l + 1) ** 2, "", [n * (l + 1), n * (2 * l + 1), n * l * l], "n (l_max + 1)²."
@fam(8)
def _(r):
    n, l = r.choice([4, 5, 6, 8]), r.choice([2, 3, 4]); return f"Number of ν = 2 invariants for {n} radial functions and l ≤ {l} (one element)", n * (n + 1) // 2 * (l + 1), "", [n * n * (l + 1), n * (l + 1) ** 2 if n * (l + 1) ** 2 != n * (n + 1) // 2 * (l + 1) else 7, n * (n + 1) // 2], "Symmetric pairs times l values."
@fam(8)
def _(r):
    K, v = r.choice([5, 8, 10, 12]), r.choice([2, 3, 4]); return f"The number of symmetric products of order {v} from {K} functions is", comb(K + v - 1, v), "", [K ** v, comb(K, v), K * v], "Combinations with repetition."
@fam(8)
def _(r):
    L = r.choice([1, 2, 3]); t = [(a, b, c) for a in range(L + 1) for b in range(a, L + 1) for c in range(b, L + 1) if c <= a + b and (a + b + c) % 2 == 0]; allt = [(a, b, c) for a in range(L + 1) for b in range(a, L + 1) for c in range(b, L + 1) if c <= a + b]; return f"How many parity-even ν = 3 triples l₁ ≤ l₂ ≤ l₃ ≤ {L} satisfy the triangle rule?", len(t), "", [len(allt) if len(allt) != len(t) else 9, len(t) + 4, (L + 1) ** 3], "Count triples with even sum and l₃ ≤ l₁ + l₂."
@fam(8)
def _(r):
    n, K = r.choice([40, 60, 80]), r.choice([50, 100, 150]); return f"Computing A for one atom with {n} neighbours and {K} basis functions needs about how many multiply–add operations?", n * K, "", [n * n * K, n + K, K * K if K * K != n * K else 7], "One pass over neighbours."
@fam(8)
def _(r):
    a = [r.randint(-4, 5) for _ in range(3)]; s = sum(a); q = sum(x * x for x in a); return f"Basis values of three neighbours are {a[0]}, {a[1]}, {a[2]}. The sum over ordered pairs j ≠ k of φ_jφ_k is", s * s - q, "", [s * s if q else s * s + 1, q, (s * s - q) / 2 if s * s != q else 3], "A² − Σφ²: the density trick with the self-interaction removed."
@fam(8)
def _(r):
    c = r.choice([-1 / 3, -.5, 0.]); nm = {-.5: "−1/2", 0.: "0"}.get(c, "−1/3"); return f"In (cos θ − c)² with c = {nm}, the coefficient of P₀ in the Legendre expansion is", 1 / 3 + c * c, "", [c * c + .001, 2 / 3, 1 / 3 - c * c + .01], "cos² θ = 1/3 P₀ + 2/3 P₂, so the constant is 1/3 + c²."
@fam(8)
def _(r):
    v = r.choice([1, 2, 3, 4, 5]); return f"A linear ACE with maximal correlation order ν = {v} has body order", v + 1, "", [v, 2 * v + 1 if v != 0 else 0, v + 2], "Centre plus ν neighbours."
@fam(8)
def _(r):
    S, n, l = r.choice([2, 3, 4, 5]), r.choice([4, 6]), r.choice([2, 3]); K = S * n; return f"For {S} species, {n} radial functions, l ≤ {l}, the number of ν = 2 invariants per central element is", K * (K + 1) // 2 * (l + 1), "", [S * n * (n + 1) // 2 * (l + 1), K * K * (l + 1), n * (n + 1) // 2 * (l + 1)], "Species joins the radial index."
@fam(8)
def _(r):
    s = [r.choice([1., 2., 4.]), r.choice([1., 2., 4.])]; v = -sqrt(sum(s)) + sqrt(s[0]) + sqrt(s[1]); return f"For ε = −√(ρ₁ + ρ₂) with ρ₁ = {s[0]:g}, ρ₂ = {s[1]:g}, the three-body term v₃ of the cluster expansion is", v, "", [-v, -sqrt(sum(s)), sqrt(sum(s)) / 2], "v₃ = ε(1,2) − ε(1) − ε(2): positive, bonds weaken each other."


# ---------------------------------------------------------------- 09
@fam(9)
def _(r):
    a, b = r.choice([25, 50, 100]), r.choice([4, 8, 16]); return f"A Deep Potential descriptor with M₁ = {a} and M₂ = {b} has how many entries?", a * b, "", [a + b, a * a, 4 * a if b != 4 else 7], "M₁ × M₂."
@fam(9)
def _(r):
    rr = r.choice([2., 2.5, 3., 4.]); return f"Inside the smooth region, s(r) = 1/r. The first column of R̃ for r = {rr:g} Å is", 1 / rr, "Å⁻¹", [1 / rr ** 2, rr, 2 / rr], "s(r) = 1/r."
@fam(9)
def _(r):
    n, a, b = r.choice([80, 100, 120]), r.choice([50, 100]), r.choice([8, 16]); return f"With {n} neighbours, M₁ = {a}, M₂ = {b}, the operations for (GᵀR̃)(R̃ᵀG_<) are about 4nM₁ + 4M₁M₂ =", 4 * n * a + 4 * a * b, "", [n * n * a, 4 * n * a * b, n * a + a * b], "Contract the neighbour index first."
@fam(9)
def _(r):
    s0, s1, k = r.choice([1e-3, 2e-3]), r.choice([1e-6, 1e-8]), r.choice([.5, .25, .75]); return f"An exponential schedule goes from {s0:g} to {s1:g}. After {100 * k:g} % of the steps the learning rate is", s0 * (s1 / s0) ** k, "", [s0 + (s1 - s0) * k, s0 * k, s0 * (s1 / s0) ** (k / 3)], "Geometric interpolation."
@fam(9)
def _(r):
    ps, pl, f = r.choice([1000, 500]), 1, r.choice([.1, .01, .5]); return f"The force prefactor starts at {ps} and ends at {pl}. When the learning rate has fallen to {f:g} of its start, it is", pl + (ps - pl) * f, "", [ps * (1 - f), ps * f * f + 2, ps / 2 if f != .5 else ps / 3], "p = p_lim + (p_start − p_lim) η/η₀."
@fam(9)
def _(r):
    H, K = r.choice([10, 30, 50, 80]), r.choice([20, 30, 44]); return f"A single-hidden-layer network with {K} inputs and {H} neurons has how many parameters (with biases)?", H * K + 2 * H + 1, "", [H * K, H * K + H, H + K + 1], "HK weights + H biases + H output weights + 1."
@fam(9)
def _(r):
    n = r.choice([100, 400, 1000, 5000]); return f"The default CMA-type population size 4 + ⌊3 ln n⌋ for n = {n} parameters is", 4 + int(3 * math.log(n)), "", [int(3 * math.log(n)), 4 + int(3 * math.log10(n)), int(sqrt(n)) + 4 if int(sqrt(n)) != int(3 * math.log(n)) else 7], "Grows only logarithmically."
@fam(9)
def _(r):
    s, x, m = r.choice([.1, .2, .5]), r.choice([.1, .3, .6]), 0; return f"For a Gaussian N(0, σ²) with σ = {s}, ∂ln π/∂m at z = {x} is", x / s ** 2, "", [x / s, x * s, s / x ** 2 if abs(s / x ** 2 - x / s ** 2) > .01 else 77], "(z − m)/σ²."
@fam(9)
def _(r):
    na, ns, sp = r.choice([1e5, 1e6]), r.choice([1e6, 1e7]), r.choice([1e7, 5e7]); return f"A model runs at {sp:.0e} atom·step/s. {na:.0e} atoms for {ns:.0e} steps take".replace("e+0", "e").replace("1e", "10^").replace("5e", "5·10^"), na * ns / sp / 3600, "h", [na * ns / sp / 60, na * ns / sp / 86400, sp / na], "atoms × steps / speed."
@fam(9)
def _(r):
    t = r.choice([30, 60, 90, 120, 150]); return f"The DeepPot-SE pair factor (1 + cos θ) for θ = {t}° equals", 1 + cos(math.radians(t)), "", [1 - cos(math.radians(t)) if t != 90 else 1.5, abs(cos(math.radians(t))) + .01, 2 + cos(math.radians(t))], "It contains l = 0 and l = 1 only."


# ---------------------------------------------------------------- 10
@fam(10)
def _(r):
    T, rc = r.choice([2, 3, 4, 5]), r.choice([4, 5, 6]); return f"The receptive field of {T} layers with r_c = {rc} Å is at most", T * rc, "Å", [rc, rc ** 2 if T != rc else 99, T + rc if T + rc != T * rc else 77], "T·r_c."
@fam(10)
def _(r):
    L, T, rc = r.choice([30, 40, 50]), r.choice([1, 2, 3, 4]), r.choice([5, 6]); v = ((L + 2 * T * rc) / L) ** 3 - 1; return f"A cubic domain of side {L} Å in bulk, {T} layer(s), r_c = {rc} Å. Ghost atoms per real atom:", v, "", [((L + T * rc) / L) ** 3 - 1, ((L + 2 * T * rc) / L) ** 2 - 1, 2 * T * rc / L], "((L + 2Tr_c)/L)³ − 1."
@fam(10)
def _(r):
    L, T, rc = r.choice([40, 60, 80]), r.choice([1, 2, 3, 4]), r.choice([5, 6]); v = ((L + 2 * T * rc) / L) ** 2 - 1; return f"A square domain of side {L} Å in a monolayer, {T} layer(s), r_c = {rc} Å. Ghost atoms per real atom:", v, "", [((L + 2 * T * rc) / L) ** 3 - 1, ((L + T * rc) / L) ** 2 - 1, 2 * T * rc / L], "((L + 2Tr_c)/L)² − 1."
@fam(10)
def _(r):
    n, rc = r.randint(1, 8), r.choice([4, 5, 6]); return f"The radial basis sin(nπr/r_c)/r with n = {n}, r_c = {rc} Å has wave number", n * pi / rc, "Å⁻¹", [n / rc, 2 * n * pi / rc, rc / (n * pi)], "k = nπ/r_c."
@fam(10)
def _(r):
    n, rc = r.choice([4, 6, 8, 10]), r.choice([5, 6]); return f"The finest radial resolution r_c/n of {n} Bessel functions with r_c = {rc} Å is", rc / n, "Å", [n / rc, rc / n ** 2, rc * n], "Half a wavelength of the highest function."
@fam(10)
def _(r):
    x = r.choice([.5, 1., 1.5, 2.]); return f"The spherical Bessel function j₀({x:g}) equals", math.sin(x) / x, "", [math.sin(x) + .001 * x, math.cos(x) / x, math.cos(x)], "sin x/x (x in radians)."
@fam(10)
def _(r):
    n, d = r.choice([32, 64, 128, 256]), r.choice([30, 50, 80]); return f"A crystal of {n} atoms with {d} neighbours each has how many directed edges?", n * d, "", [n * d // 2, n * (n - 1), n + d], "One per ordered pair."
@fam(10)
def _(r):
    d = r.randint(8, 40); return f"An atom with {d} edges gives how many angles in the line graph (unordered)?", comb(d, 2), "", [d * d, d, d * (d - 1)], "d(d − 1)/2."
@fam(10)
def _(r):
    d = r.choice([1.4, 1.42, 1.5, 2.3]); return f"In a regular hexagon with side {d} Å, the second-neighbour distance is", sqrt(3) * d, "Å", [2 * d, sqrt(2) * d, 1.5 * d], "√3 d for 120° angles. A cutoff below it cannot separate the ring from two triangles."
@fam(10)
def _(r):
    e, k = r.choice([64, 89, 94]), r.choice([64, 128, 256]); return f"An embedding table for {e} elements with {k} channels contains how many numbers?", e * k, "", [e + k, k * k if k != e else 7, e * e], "One vector per element."


# ---------------------------------------------------------------- 11
@fam(11)
def _(r):
    l = r.randint(1, 8); return f"The dimension of the SO(3) irrep with l = {l} is", 2 * l + 1, "", [l, (l + 1) ** 2, 2 * l], "2l + 1."
@fam(11)
def _(r):
    l = r.randint(1, 7); return f"How many spherical harmonics have l ≤ {l}?", (l + 1) ** 2, "", [2 * l + 1, l * l, (l + 1) * (l + 2)], "Σ(2l+1) = (l_max+1)²."
@fam(11)
def _(r):
    a, b = r.randint(1, 4), r.randint(1, 4); return f"How many irreps appear in {a} ⊗ {b}?", 2 * min(a, b) + 1, "", [a + b + 1 if a != b else a + 5, (2 * a + 1) * (2 * b + 1), 2 * max(a, b) + 1 if a != b else 2 * a + 3], "l from |a − b| to a + b: 2 min(a, b) + 1 values."
@fam(11)
def _(r):
    a, b = r.randint(1, 4), r.randint(1, 4); return f"The tensor product {a} ⊗ {b} has total dimension", (2 * a + 1) * (2 * b + 1), "", [2 * (a + b) + 1 if a * b else 3, a * b + 1, (2 * a + 1) + (2 * b + 1)], "Product of the two dimensions."
@fam(11)
def _(r):
    a, b, c, d = r.choice([16, 32, 64, 128]), r.choice([8, 16, 32]), r.choice([0, 8, 16]), 0; return f"A feature of type {a}x0e + {b}x1o + {c}x2e stores how many numbers per atom?", a + 3 * b + 5 * c, "", [a + b + c + 1, a + 2 * b + 3 * c, 3 * (a + b + c)], "1, 3 and 5 components per channel."
@fam(11)
def _(r):
    l = r.randint(0, 6); return f"Σ_m Y_lm² for l = {l} on any direction equals", (2 * l + 1) / (4 * pi), "", [1.0, (2 * l + 1) / (2 * pi), (2 * l + 1.0) + .5], "(2l + 1)/4π, from the addition theorem with P_l(1) = 1."
@fam(11)
def _(r):
    n = r.randint(1, 4); K = r.choice([8, 16, 32]); return f"Equivariant linear mixing of {K} input channels to {K} output channels for types l = 0…{n} has how many weights (no bias)?", (n + 1) * K * K, "", [K * K * (n + 1) ** 2, K * K * (2 * n + 1), K * (n + 1)], "One K × K matrix per l; m is never mixed."
@fam(11)
def _(r):
    h, d = r.choice([.02, .05, .1]), 1.42; return f"In graphene (d = 1.42 Å) one atom is raised by {h} Å. To first order, |Σ r̂_z| at that atom is", 3 * h / d, "", [3 * h * h / d ** 2, h / d, 3 * h], "3h/d: linear in h."
@fam(11)
def _(r):
    h, d = r.choice([.02, .05, .1]), 1.42; return f"In graphene (d = 1.42 Å) one atom is raised by {h} Å. Each of its bonds lengthens by about", h * h / 2 / d, "Å", [h / d, h * h / d, h], "h²/2d: quadratic in h."
@fam(11)
def _(r):
    t = r.choice([30, 45, 60, 109.47, 120]); c = cos(math.radians(t)); return f"P₂(cos θ) for θ = {t}° is", (3 * c * c - 1) / 2, "", [c * c + .021, (3 * c * c + 1) / 2, c + .013], "(3cos²θ − 1)/2. At 109.47° cos²θ = 1/9."


# ---------------------------------------------------------------- 12
@fam(12)
def _(r):
    a, b = r.choice([(0, 1), (1, 1), (1, 2), (2, 2), (0, 2), (1, 3), (2, 3)]); return f"How many values of the filter order l₂ connect input l₁ = {a} to output l₃ = {b} (ignoring parity)?", 2 * min(a, b) + 1, "", [a + b + 2, 2 * max(a, b) + 2, 2 * min(a, b) + 3], "|l₁ − l₃| ≤ l₂ ≤ l₁ + l₃."
@fam(12)
def _(r):
    n = r.choice([16, 25, 36, 49, 64]); return f"Messages of unit variance are summed over {n} neighbours. The standard deviation of the sum is", int(sqrt(n)), "", [n, 1, n * n], "√n, hence the normalisation."
@fam(12)
def _(r):
    L = r.choice([1, 2, 3, 4]); return f"With one extra neighbour per layer, an Allegro model with {L} layer(s) has body order (tensor track)", L + 2, "", [L, 2 * L + 3, L + 5], "Centre + initial neighbour + one per layer."
@fam(12)
def _(r):
    N, d, k = r.choice([1000, 10000, 100000]), r.choice([30, 40, 60]), r.choice([64, 128]); return f"Allegro stores {k} scalars (4 bytes) on every ordered pair. For {N} atoms with {d} neighbours this is", N * d * k * 4 / 1e6, "MB", [N * k * 4 / 1e6, N * d * 4 / 1e6, N * d * k / 1e6], "Pairs × channels × 4 bytes."
@fam(12)
def _(r):
    K = r.choice([32, 64, 128]); return f"PaiNN with {K} channels stores per atom (scalars and vectors)", 4 * K, "numbers", [K, 2 * K, 3 * K], "K + 3K."
@fam(12)
def _(r):
    t = r.choice([60, 90, 120, 180]); return f"Two neighbours at angle {t}° contribute unit vectors. |r̂₁ + r̂₂|² equals", 2 + 2 * cos(math.radians(t)), "", [2 - 2 * cos(math.radians(t)) if t != 90 else 1.5, 1 + cos(math.radians(t)) + .01, 4.0], "2 + 2cos θ: the angle appears in a sum over single neighbours."
@fam(12)
def _(r):
    rc, T = r.choice([4, 5, 6]), r.choice([3, 4, 5]); return f"NequIP with {T} layers and r_c = {rc} Å, against Allegro with the same cutoff: ratio of halo thickness", T, "", [1, T * rc, rc if rc != T else T + 5], "T·r_c against r_c."
@fam(12)
def _(r):
    a, b = r.choice([(.4, .25), (.5, .25), (.45, .3)]); n = r.choice([16, 100]); return f"Two models start from the same error at n = 10 with exponents {a} and {b}. At n = {10 * n} the error ratio (worse/better) is", n ** (a - b), "", [a / b, n * (a - b), n ** (a + b)], "n^(b₁ − b₂) for the additional factor in data."
@fam(12)
def _(r):
    lm, K = r.choice([1, 2, 3]), r.choice([16, 32, 64]); return f"NequIP features with {K} channels for each l ≤ {lm} (one parity) contain per atom", K * (lm + 1) ** 2, "numbers", [K * (lm + 1), K * (2 * lm + 1), K * lm * lm + 1], "K Σ(2l + 1)."
@fam(12)
def _(r):
    d, n = r.choice([6.2, 6.5, 6.0]), r.choice([3.1, 3.13]); return f"In a TMD stack the layer spacing is {d} Å and each layer is {n} Å thick between chalcogen planes. The vertical gap between facing chalcogen planes is", d - n, "Å", [d, d + n, d / 2 + .3], "A cutoff must exceed this gap clearly to see the next layer."


# ---------------------------------------------------------------- 13
@fam(13)
def _(r):
    v, T = r.choice([1, 2, 3, 4]), r.choice([1, 2, 3]); n = 1
    for _k in range(T): n = 1 + v * n
    return f"Maximal body order for correlation ν = {v} and {T} layer(s) with linear updates:", n, "", [v * T + 2 if v * T + 2 != n else n + 3, v ** T + 5, T + v + 7], "Iterate b → 1 + νb, starting from 1."
@fam(13)
def _(r):
    K, n = r.choice([32, 64, 128]), r.choice([2, 3]); return f"Full channel products of order {n} with K = {K} would give K^{n} combinations; MACE keeps K. The reduction factor is", K ** (n - 1), "", [K, K ** n, n * K] if n == 3 else [K * K, 2 * K, K // 2], "K^(ν−1)."
@fam(13)
def _(r):
    K, L = r.choice([64, 128, 256]), r.choice([0, 1, 2]); return f"Hidden features with {K} channels and max_L = {L} contain how many numbers per atom?", K * (L + 1) ** 2, "", [K * (L + 1) + (1 if L == 0 else 0), K * (2 * L + 1) + (2 if L == 0 else 1), K * (L + 2) ** 2], "K (max_L + 1)²."
@fam(13)
def _(r):
    n, b = r.choice([500, 1000, 2000]), r.choice([2, 4, 5, 10]); return f"{n} training frames with batch size {b}: gradient steps per epoch", n // b, "", [n, n * b, b], "Frames divided by batch size."
@fam(13)
def _(r):
    n, b, e = r.choice([400, 1000]), r.choice([2, 4, 5]), r.choice([100, 200, 300]); return f"{n} frames, batch size {b}, {e} epochs: total gradient steps", n // b * e, "", [n * e, n * b * e, n // b + e], "Steps per epoch × epochs."
@fam(13)
def _(r):
    a, b = r.randint(1, 3), r.randint(1, 5); e = (-4.6, -1.08); E = r.choice([-20.5, -21.2, -60.1]); return f"With E₀(Mo) = −4.60 eV and E₀(S) = −1.08 eV, the reference energy of Mo{a if a > 1 else ''}S{b if b > 1 else ''} is", a * e[0] + b * e[1], "eV", [e[0] + e[1] - .01, a * e[1] + b * e[0] - .02, (a + b) * (e[0] + e[1]) / 2 - .03], "Σ n_Z E₀(Z)."
@fam(13)
def _(r):
    d, t = r.choice([.99, .999, .9999]), 0; return f"An exponential moving average with decay {d} averages over roughly how many steps?", round(1 / (1 - d)), "", [round(d * 10), round(1 / (1 - d) ** .5) + 1, round(10 / (1 - d))], "1/(1 − decay)."
@fam(13)
def _(r):
    ps, n = r.choice([10, 20, 50]), r.choice([1000, 5000, 10000]); s = r.choice([1e5, 2e5, 5e5]); return f"A MACE model runs at {int(s)} atom·steps per second. {ps} ps (1 fs steps) of {n} atoms take", ps * 1000 * n / s / 3600, "h", [ps * n / s / 3600 * 100, ps * 1000 * n / s / 60, ps * 1000 * n / s / 86400], "steps × atoms / throughput."
@fam(13)
def _(r):
    l1, l2, l3 = r.randint(0, 3), r.randint(0, 3), r.randint(0, 3); ok = abs(l1 - l2) <= l3 <= l1 + l2 and (l1 + l2 + l3) % 2 == 0; tri = abs(l1 - l2) <= l3 <= l1 + l2; v = "allowed" if ok else "forbidden by the triangle rule" if not tri else "forbidden by parity"; return f"The scalar coupling (l₁, l₂, l₃) = ({l1}, {l2}, {l3}) in an energy is", v, "", [x for x in ("allowed", "forbidden by the triangle rule", "forbidden by parity") if x != v], "Triangle rule and even sum are required."
@fam(13)
def _(r):
    w1, w2, e, f = r.choice([1, 10]), r.choice([10, 100]), r.choice([.002, .005]), r.choice([.02, .05]); return f"Loss = {w1}·(energy RMSE)² + {w2}·(force RMSE)² with {1000 * e:g} meV/atom and {1000 * f:g} meV/Å (values in eV). It equals", w1 * e * e + w2 * f * f, "", [w1 * e + w2 * f, w2 * e * e + w1 * f * f, sqrt(w1 * e * e + w2 * f * f)], "Forces usually dominate."


# ---------------------------------------------------------------- 14
@fam(14)
def _(r):
    a, b = r.choice([(1, 2), (2, 4), (2, 6), (3, 6), (1, 4), (4, 6)]); return f"With l_max⁶ scaling, going from l_max = {a} to {b} multiplies the cost by", (b / a) ** 6, "", [(b / a) ** 3, (b / a) ** 2, 6 * b / a], "Full SO(3) products."
@fam(14)
def _(r):
    a, b = r.choice([(1, 2), (2, 4), (2, 6), (3, 6), (1, 4), (4, 6)]); return f"With the SO(2) (eSCN) scaling l_max³, going from l_max = {a} to {b} multiplies the cost by", (b / a) ** 3, "", [(b / a) ** 6, (b / a) ** 2 if b / a != 1 else 2, 3 * b / a], "Cubic."
@fam(14)
def _(r):
    z = [r.choice([0, 1, 2]) for _ in range(3)]; s = sum(exp(x) for x in z); return f"Softmax of scores ({z[0]}, {z[1]}, {z[2]}): the weight of the first neighbour is", exp(z[0]) / s, "", [z[0] / sum(z) + .012 if sum(z) else .5, 1 - exp(z[0]) / s, exp(z[0]) / (s - exp(z[0])) + .003], "e^z₁/Σe^z."
@fam(14)
def _(r):
    l = r.randint(1, 8); return f"In the edge-aligned frame, how many of the {2 * l + 1} components of the l = {l} edge harmonic are nonzero?", 1, "", [2 * l + 1, l + 1, 2 * l], "Only m = 0."
@fam(14)
def _(r):
    l = r.randint(1, 8); return f"The nonzero edge harmonic Y_{l}0 along its own axis has the value", sqrt((2 * l + 1) / 4 / pi), "", [(2 * l + 1) / 4 / pi if l != 6 else 2., 1 / sqrt(4 * pi), sqrt(2 * l + 1)], "√((2l+1)/4π)."
@fam(14)
def _(r):
    d, t = r.choice([.1, .2, .5]), r.choice([100, 200, 1000]); return f"NVE energy rises by {d} meV/atom per ps. After {t} ps the temperature equivalent ΔE/(3k_B) is", d * t / 1000 / (3 * KB), "K", [d * t / 1000 / KB, d * t / 1000 / (1.5 * KB), d * t], "A harmonic solid stores 3k_BT per atom."
@fam(14)
def _(r):
    c, a = r.choice([.01, .02, .05]), r.choice([.1, .2, .5]); return f"A rotational force c(−y, x) with c = {c} eV/Å² does how much work over one circle of radius {a} Å?", 2 * c * pi * a * a * 1000, "meV", [c * pi * a * a * 1000, 2 * pi * a * c * 1000 * 1.01, c * a * a * 1000], "Curl 2c times the area πa² (Stokes)."
@fam(14)
def _(r):
    a, b = r.choice([1e6, 5e6]), r.choice([30, 60, 90]); return f"A model with {b} million parameters in single precision occupies", b * 4., "MB", [b * 8., b * 1., b * .4], "4 bytes each."
@fam(14)
def _(r):
    n, s = r.choice([4, 16, 25, 100]), r.choice([2, 5, 8]); return f"A symmetry error of {s} meV is averaged over {n} independent random rotations. The remaining error is about", s / sqrt(n), "meV", [s / n, s, s / n ** .25 + .01], "Falls as 1/√n."
@fam(14)
def _(r):
    e = r.choice([4, 8, 16, 32]); return f"A mixture of {e} linear experts is merged before MD. Compared with evaluating all experts, the linear layers cost", 1 / e, "of the time", [1., e / 100 + .001, 1 / e ** 2], "One merged matrix instead of e."


# ---------------------------------------------------------------- 15
@fam(15)
def _(r):
    tp, fp, fn = r.choice([80, 90, 180]), r.choice([10, 20, 30]), r.choice([10, 20, 40]); return f"TP = {tp}, FP = {fp}, FN = {fn}. The F1 score is", 2 * tp / (2 * tp + fp + fn), "", [tp / (tp + fp + fn), tp / (tp + fp) if fp != fn else .51, tp / (tp + fn) + .001 if fp != fn else .62], "2TP/(2TP + FP + FN)."
@fam(15)
def _(r):
    tp, fp = r.choice([80, 90, 150]), r.choice([10, 20, 30]); return f"TP = {tp}, FP = {fp}. Precision is", tp / (tp + fp), "", [fp / (tp + fp), 1 - fp / tp + .0001 if tp != fp else .3, tp / (tp + 2 * fp)], "TP/(TP + FP)."
@fam(15)
def _(r):
    f, k, d = r.choice([.8, .88, .92]), r.choice([.2, .4, .8, 1.6]), r.choice([.06, .075, .09]); v = .5 * f + .4 * (1 - k / 2) + .1 * (1 - d / .15); return f"F1 = {f}, κ_SRME = {k}, RMSD = {d} Å. The CPS is", v, "", [.5 * f + .4 * (1 - k) + .1 * (1 - d / .15) + .001, (f + 1 - k / 2 + 1 - d / .15) / 3, .5 * f + .4 * k / 2 + .1 * d / .15], "0.5 F1 + 0.4(1 − κ/2) + 0.1(1 − RMSD/0.15)."
@fam(15)
def _(r):
    s = r.choice([.7, .75, .8, .85, .9, .95]); return f"The force parity slope is {s}. Phonon frequencies are too low by about", 100 * (1 - sqrt(s)), "%", [100 * (1 - s), 100 * (1 - s) / 4, 100 * (1 / s - 1) + .1], "1 − √s."
@fam(15)
def _(r):
    d1, d2, k = r.choice([256, 512, 1024]), r.choice([256, 512]), r.choice([4, 8, 16]); return f"LoRA of rank {k} on a {d1} × {d2} matrix trains how many numbers?", k * (d1 + d2), "", [d1 * d2, k * d1 * d2 // 100, k * k], "r(d_in + d_out)."
@fam(15)
def _(r):
    d, k = r.choice([256, 512, 1024]), r.choice([4, 8, 16]); return f"For a {d} × {d} matrix, LoRA of rank {k} trains what fraction of the parameters?", 100 * 2 * k / d, "%", [100 * k / d, 100 * (k / d) ** 2, 100 * k * k / d], "2rd/d² = 2r/d."
@fam(15)
def _(r):
    s, l = r.choice([.1, .3, 1., 3.]), r.choice([.1, 1.]); return f"A direction with σ² = {s} and prior λ = {l} centred on the pre-trained value moves towards the new data by the fraction", s / (s + l), "", [l / (s + l) if s != l else .7, s * l + .001, 1. if s < 5 else .5], "σ²/(σ² + λ)."
@fam(15)
def _(r):
    e, k, n = r.choice([.01, .001]), r.choice([1, 10, 50]), r.choice([10, 100, 500]); v = 1 - (1 - e * k) ** n; return f"Learning rate {e}, curvature {k}, {n} steps: the fraction 1 − (1 − ηλ)ⁿ of the way to the optimum is", v, "", [e * k + .0001, (1 - e * k) ** n if abs(v - .5) > .01 else .3, min(.999, 1 - (1 - e * k) ** (n / 4))], "Early stopping leaves flat directions near their start."
@fam(15)
def _(r):
    a, b, c = r.choice([-3.1, -4.2]), r.choice([.02, .05, .08]), r.choice([.01, .02]); return f"A compound lies {1000 * b:g} meV/atom above the hull. The model's error of this difference is ±{1000 * c:g} meV/atom. In units of the error, its distance from stability is", b / c, "", [c / b, b - c + .001, b / c / 2], "Differences, not total energies, decide."
@fam(15)
def _(r):
    n = r.choice([50, 100, 200]); a = r.choice([48, 64, 72]); return f"A fine-tuning set of {n} frames with {a} atoms contains how many force components?", 3 * n * a, "", [n * a, 3 * a, 3 * n], "This is why few frames suffice."


# ---------------------------------------------------------------- 16
@fam(16)
def _(r):
    q, d = r.choice([1, 2]), r.choice([2., 2.82, 5., 10.]); return f"Two opposite charges ±{q}e at {d:g} Å in vacuum have the energy", -14.4 * q * q / d, "eV", [-14.4 * q / d if q != 1 else -7.2 / d, -14.4 * q * q / d ** 2, -13.6 * q * q / d - .5], "−14.40 q²/r in eV and Å."
@fam(16)
def _(r):
    z, rc = r.choice([(3.35, 5), (3.35, 6), (3.35, 8), (3.35, 10), (3.1, 6), (3.6, 7)]); return f"Layers are {z} Å apart and the model cutoff is {rc} Å. The lost fraction of dispersion energy is", 100 * (z / rc) ** 4, "%", [100 * (z / rc) ** 6, 100 * (z / rc) ** 2, 100 * z / rc], "(z/r_c)⁴."
@fam(16)
def _(r):
    a, b = r.choice([(3.35, 3.55), (3.35, 3.7), (3.35, 6.7), (3., 3.3)]); return f"Increasing the interlayer distance from {a} to {b} Å reduces the dispersion energy per area to what fraction?", (a / b) ** 4, "", [(a / b) ** 6, a / b, (a / b) ** 3], "z⁻⁴."
@fam(16)
def _(r):
    c, n, z = r.choice([12, 15.5, 20]), .382, r.choice([3.35, 3.5, 4.]); return f"An atom sits {z} Å above a graphene sheet (0.382 atoms/Å²) with C₆ = {c} eV Å⁶. Its dispersion energy −πC₆n/2z⁴ is", -1000 * pi * c * n / 2 / z ** 4, "meV", [-1000 * c / z ** 6, -1000 * pi * c * n / z ** 4, -1000 * pi * c * n / 6 / z ** 3], "Integral of −C₆/r⁶ over the plane."
@fam(16)
def _(r):
    s, k = r.choice([.5, 1., 1.5]), r.choice([1., 2., 3.]); return f"The Gaussian factor exp(−σ²k²/2) for σ = {s:g} Å and k = {k:g} Å⁻¹ is", exp(-s * s * k * k / 2), "", [exp(-s * k) if s * k != 2 else .3, exp(-s * s * k * k), exp(-s * k * k / 2) if s != 1 else .77], "It makes the reciprocal sum converge."
@fam(16)
def _(r):
    q, s = r.choice([1, 2]), r.choice([.5, .8, 1., 1.5]); return f"The Ewald self-energy q²/(√(2π)σ) for q = {q}e, σ = {s:g} Å is (× 14.40 eV Å)", 14.4 * q * q / sqrt(2 * pi) / s, "eV", [14.4 * q * q / s, 14.4 * q * q / sqrt(pi) / s, 14.4 * q * q / sqrt(2 * pi) * s + .01], "Subtracted once per ion."
@fam(16)
def _(r):
    a, z = r.choice([2.46, 3.16]), r.choice([3., 5., 8.]); k = 4 * pi / sqrt(3) / a; return f"The smallest reciprocal vector of a hexagonal sheet with a = {a} Å is 4π/√3a. The factor e^(−kz) at z = {z:g} Å is", exp(-k * z), "", [exp(-z / a), 1 / (k * z), exp(-k * z / 4)], "Fields of a neutral non-polar sheet die off extremely fast."
@fam(16)
def _(r):
    c1, c2, J1, J2, R = r.choice([0, 1]), r.choice([3, 4, 5]), 5, 5, r.choice([6, 8, 10]); q = (c2 - c1) / (J1 + J2 - 2 * 14.4 / R); return f"Two atoms: χ₁ = {c1}, χ₂ = {c2} V, J₁ = J₂ = 5 eV/e², point-charge interaction 14.4/{R} eV. Neutral charge equilibration gives q₁ =", q, "e", [(c2 - c1) / (J1 + J2), -q, (c2 - c1) / (J1 + J2 + 2 * 14.4 / R)], "q₁ = (χ₂ − χ₁)/(J₁ + J₂ − 2·14.4/R)."
@fam(16)
def _(r):
    t, l = r.choice([(5., 8.), (8., 10.), (17., 22.), (41., 48.)]); return f"ω_TO = {t:g} THz and ω_LO = {l:g} THz. By the Lyddane–Sachs–Teller relation ε₀/ε∞ =", (l / t) ** 2, "", [l / t, (t / l) ** 2, (l / t) ** 4], "(ω_LO/ω_TO)²."
@fam(16)
def _(r):
    q, re, S = r.choice([.01, .05, .1]), r.choice([8, 20, 40]), 0; return f"In 2D the LO–TO term varies as q/(1 + r_eff q). For r_eff = {re} Å, q = {q} Å⁻¹, it reaches what fraction of its saturation value 1/r_eff?", re * q / (1 + re * q), "", [1 / (1 + re * q) if abs(re * q - 1) > .01 else .7, re * q + .001, q], "x/(1 + x) with x = r_eff q."


# ---------------------------------------------------------------- 17
@fam(17)
def _(r):
    J, z = r.choice([5, 10, 20]), r.choice([4, 6, 8]); return f"E = −Σ_pairs J e_i·e_j with J = {J} meV and {z} neighbours. The energy difference FM − AFM (all neighbours antiparallel) per atom is", -J * z, "meV", [-J * z / 2, -2 * J * z, J * z], "z/2 bonds per atom, each changing by 2J."
@fam(17)
def _(r):
    J, z = r.choice([5, 10, 15, 20]), r.choice([4, 6, 8, 12]); return f"Pair energy −J e_i·e_j with classical unit vectors, z = {z} neighbours and J = {J} meV. The mean-field Curie temperature zJ/3k_B is", z * J / 1000 / 3 / KB, "K", [z * J / 1000 / KB, z * J / 1000 / 6 / KB, J / 1000 / 3 / KB], "Classical unit vectors: ⟨e⟩ = L(βzJ⟨e⟩), L(x) ≈ x/3."
@fam(17)
def _(r):
    J, t = r.choice([5, 10, 20]), r.choice([60, 90, 120, 180]); return f"Pair energy −J e₁·e₂ with J = {J} meV. Rotating one spin from 0° to {t}° costs", J * (1 - cos(math.radians(t))), "meV", [J * cos(math.radians(t)) + .01, J * math.radians(t), J * math.sin(math.radians(t)) + .02], "J(1 − cos θ)."
@fam(17)
def _(r):
    D, J = r.choice([.5, 1, 2]), r.choice([5, 10, 20]); return f"For energy −J cos θ − D sin θ with J = {J} and D = {D} meV, the canting angle is", math.degrees(math.atan(D / J)), "degrees", [math.degrees(D / J) / 2, math.degrees(math.atan(J / D)), D / J * 100], "tan θ = D/J."
@fam(17)
def _(r):
    B = r.choice([1, 5, 10, 50]); return f"The precession frequency of an electron spin (28.0 GHz/T) in {B} T is", 28. * B, "GHz", [14. * B, 28. / B if B != 1 else 56, 2 * pi * 28 * B], "γ/2π = 28.0 GHz/T for g = 2."
@fam(17)
def _(r):
    m, B = r.choice([1, 2, 3]), r.choice([1, 10]); return f"The Zeeman energy m·B for m = {m} μ_B in B = {B} T is", .05788 * m * B, "meV", [.05788 * B * 10 * m, .6717 * m * B, .05788 * m / B + .003], "μ_B = 0.05788 meV/T."
@fam(17)
def _(r):
    a = r.choice([.01, .05, .1]); return f"With Gilbert damping α = {a}, the spin relaxes in roughly 1/(2πα) precession periods, that is", 1 / (2 * pi * a), "periods", [1 / a, 2 * pi * a, 1 / (pi * a)], "Damping rate αω."
@fam(17)
def _(r):
    a, b = r.choice([(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (0, 2)]); n = {0: "s", 1: "p", 2: "d"}; return f"An {n[a]}–{n[b]} Hamiltonian block (no spin) has how many matrix elements?", (2 * a + 1) * (2 * b + 1), "", [2 * (a + b) + 2, a + b + 4 if a + b + 4 != (2 * a + 1) * (2 * b + 1) else 10, (2 * a + 1) * (2 * b + 1) * 2 + 1], "(2l₁+1)(2l₂+1)."
@fam(17)
def _(r):
    n = r.choice([13, 18, 26]); N = r.choice([100, 1000]); return f"{N} atoms with {n} spatial orbitals each, with spin–orbit coupling: dimension of H", 2 * n * N, "", [n * N, n * n * N, 4 * n * N], "Spin doubles the basis."
@fam(17)
def _(r):
    Z, E = r.choice([1.1, 2, 2.7]), r.choice([.01, .05, .1]); return f"The force on an ion with Born charge {Z} e in a field of {E} V/Å is", Z * E, "eV/Å", [Z / E, Z * E / 2, E / Z], "F = Z*E."


# ---------------------------------------------------------------- 18
@fam(18)
def _(r):
    v = [r.choice([1., 1.2, 1.4, 1.5, .8, .9]) for _ in range(3)]; v[2] = v[0] + .3; m = sum(v) / 3; s = sqrt(sum((x - m) ** 2 for x in v) / 2); return f"Three committee members predict {v[0]}, {v[1]} and {v[2]:.1f} eV/Å. The sample standard deviation is", s, "eV/Å", [s * sqrt(2 / 3), max(v) - min(v) + .01, s * s], "Divide by M − 1 = 2."
@fam(18)
def _(r):
    m, N = r.choice([20, 50, 100, 200]), r.choice([1000, 2000, 5000]); return f"{N} label rows and {m} coefficients: the average leverage is", m / N, "", [N / m, 1 / m if abs(1 / m - m / N) > 1e-6 else .9, m / N / 2], "Leverages sum to m."
@fam(18)
def _(r):
    k = r.choice([.2, .5, 1, 3]); return f"A new row has leverage h = {k}. Adding it multiplies det(AᵀA) by", 1 + k, "", [k + .001, 1 / (1 + k), (1 + k) ** 2], "Matrix determinant lemma."
@fam(18)
def _(r):
    h, s = r.choice([.01, .04, .25, 1]), r.choice([10, 20, 50]); return f"Noise σ = {s} meV and leverage h = {h}: the standard deviation of the fitted value is", s * sqrt(h), "meV", [s * h if h != 1 else 2 * s, s, s / sqrt(h) if h != 1 else s / 2], "σ√h."
@fam(18)
def _(r):
    x = r.choice([1.2, 1.5, 2., 3.]); return f"A linear model ε = c₀ + c₁x has active points x = −1 and 1. The extrapolation grade at x = {x:g} is", (1 + x) / 2, "", [x, (x - 1) / 2 + .001, 1 + x], "γ = max((1 + x)/2, |1 − x|/2)."
@fam(18)
def _(r):
    e = [r.choice([1, 2, 3]) for _ in range(3)]; v = sqrt(sum(x * x for x in e) / 3); return f"Ratios error/σ on a calibration set are {e[0]}, {e[1]}, {e[2]}. The scaling factor α is", v, "", [sum(e) / 3 if len(set(e)) > 1 else v / 2, v * v if v != 1 else 2, 1 / v if v != 1 else .5], "α² = mean of (e/σ)²."
@fam(18)
def _(r):
    N, d = r.choice([19, 39, 99, 199]), r.choice([.1, .05]); k = math.ceil((N + 1) * (1 - d) - 1e-9); return f"Conformal prediction with {N} calibration scores and δ = {d} uses the k-th smallest score with k =", k, "", [N, int(N * d) + 1, k - 5], "k = ⌈(N + 1)(1 − δ)⌉."
@fam(18)
def _(r):
    n, b, v = r.choice([5, 10]), r.choice([2., 3.]), r.choice([1., 2.]); return f"Squared bias {b:g}² and variance {v:g}² per model (meV²). The RMSE of the mean of {n} independent models is", sqrt(b * b + v * v / n), "meV", [sqrt(b * b + v * v), sqrt((b * b + v * v) / n), b / n + .01], "Averaging removes variance only."
@fam(18)
def _(r):
    n, t, c = r.choice([50, 100]), r.choice([.5, 1, 2]), r.choice([5, 10]); return f"{c} active-learning rounds label {n} structures each at {t} node-hours. The cost is", c * n * t, "node-hours", [n * t, c * n / t if t != 1 else c * n / 2, c * t], "Rounds × structures × cost."
@fam(18)
def _(r):
    s, k = r.choice([(1, 68.3), (2, 95.4), (3, 99.7)]); return f"For Gaussian, calibrated errors, what percentage lies within ±{s}σ?", k, "%", [100 - k, k / 2, {1: 50., 2: 90., 3: 95.4}[s]], "erf(s/√2)."


# ---------------------------------------------------------------- 19
@fam(19)
def _(r):
    f, n = r.choice([(48, "graphene"), (16, "silicon"), (110, "water"), (12, "MoS₂"), (9, "copper"), (40, "diamond")]); return f"The highest frequency of {n} is about {f} THz. Verlet becomes unstable above Δt = 2/ω =", 1000 / (pi * f), "fs", [1000 / f, 2000 / f, 1000 / (2 * pi * f)], "ω = 2πν, so Δt_max = 1/(πν)."
@fam(19)
def _(r):
    N = r.choice([32, 100, 200, 1000, 10000]); return f"The relative temperature fluctuation √(2/3N) for N = {N} atoms is", 100 * sqrt(2 / 3 / N), "%", [100 / sqrt(3 * N) / 2, 100 * 2 / 3 / N, 100 / N ** .25], "Canonical ensemble."
@fam(19)
def _(r):
    m, t, n = *r.choice([(12, "C"), (28, "Si"), (96, "Mo"), (63.5, "Cu")]), 0; T = r.choice([300, 600, 1000]); v = sqrt(3 * KB * T * 9.648533e-3 / m) * 1e5; return f"The rms thermal speed of {t} atoms (mass {m} amu) at {T} K is", v, "m/s", [v / sqrt(3), v * sqrt(2), v / 10], "√(3k_BT/M)."
@fam(19)
def _(r):
    m, t, d = r.choice([2., 5., 10., 20.]), r.choice([10, 50, 100]), r.choice([2, 3]); return f"In {d}D, a mean-square displacement of {m:g} Å² after {t} ps gives D =", m / (2 * d * t) * 1e-4, "cm²/s", [m / (d * t) * 1e-4, m / t * 1e-4, m / (2 * d * t) * 1e-8], "MSD = 2dDt; 1 Å²/ps = 10⁻⁴ cm²/s."
@fam(19)
def _(r):
    T = r.choice([100, 300, 600, 1000, 1500]); return f"k_BT at {T} K is", KB * T * 1000, "meV", [KB * T * 1500, KB * T * 100, KB * T * 3000], "8.617·10⁻⁵ eV/K."
@fam(19)
def _(r):
    n, T = r.choice([10, 20, 40, 48]), r.choice([100, 300, 1000]); x = 4.135667e-3 * n / KB / T; return f"The classicality parameter hν/k_BT for ν = {n} THz at {T} K is", x, "", [x / (2 * pi), 1 / x, x * 2 * pi], "Above about 1 the mode is quantum."
@fam(19)
def _(r):
    n, T = r.choice([10, 20, 40]), r.choice([150, 300, 1000]); x = 4.135667e-3 * n / KB / T; c = x * x * exp(x) / (exp(x) - 1) ** 2; return f"The quantum heat capacity (in k_B) of a {n} THz mode at {T} K is", c, "", [1.0 if c < .97 else .5, exp(-x), 1 - c if abs(c - .5) > .01 else .8], "x²eˣ/(eˣ − 1)² with x = hν/k_BT."
@fam(19)
def _(r):
    N, e = r.choice([32, 64, 128]), r.choice([1., 2., 3.]); v = e * sqrt(N); return f"Independent errors of {e:g} meV per atom in a cell of {N} atoms give a total-energy spread of", v, "meV", [e * N, e, e / sqrt(N)], "√N growth; compare with k_BT for free-energy perturbation."
@fam(19)
def _(r):
    g, t = r.choice([.1, 1, 5, 10]), 0; return f"Langevin friction γ = {g} ps⁻¹ corresponds to a velocity relaxation time of", 1 / g if g != 1 else 1.0, "ps", [g if g != 1 else 10., 2 * pi / g, g * 10 + 1.5], "1/γ."
@fam(19)
def _(r):
    k, h = r.choice([1000, 3000, 100]), r.choice([(3.35, 6.7), (3.35, 5.), (6.15, 3.1)]); return f"κ = {k} W/mK was computed with a thickness of {h[0]} Å. With {h[1]} Å it becomes", k * h[0] / h[1], "W/mK", [k * h[1] / h[0], k, k * (h[0] / h[1]) ** 2], "κh is invariant."


# ---------------------------------------------------------------- 20
@fam(20)
def _(r):
    a, b, c = r.choice([(166, 64, 80), (168, 121, 75), (107, 61, 28), (1079, 125, 578), (521, 201, 160)]); return f"C₁₁ = {a}, C₁₂ = {b}, C₄₄ = {c} GPa. The Zener anisotropy is", 2 * c / (a - b), "", [c / (a - b), (a - b) / 2 / c, 2 * c / (a + b)], "2C₄₄/(C₁₁ − C₁₂)."
@fam(20)
def _(r):
    p = r.randint(1, 12); return f"A crystal with {p} atoms per primitive cell has how many optical branches?", 3 * p - 3, "", [3 * p, p - 1 if p > 1 else 2, 3 * p - 6 if p > 2 else 5], "3p − 3."
@fam(20)
def _(r):
    N, e = r.choice([64, 216, 512]), r.choice([.5, 1, 2]); return f"A constant uncompensated error of {e} meV/atom in one of two {N}-atom energies shifts a defect energy by", N * e / 1000, "eV", [e / 1000, sqrt(N) * e / 1000, N * e / 100], "N × error: errors must cancel."
@fam(20)
def _(r):
    v = r.choice([-300.12, -400.55]); N = r.choice([64, 216]); eb = r.choice([-4.63, -5.42]); f = r.choice([3.6, 4.1, 2.9]); E1 = (N - 1) * eb + f; return f"E(bulk) = {eb} eV/atom; a {N}-atom cell with one vacancy has {E1:.2f} eV ({N - 1} atoms). The vacancy formation energy is", E1 - (N - 1) * eb, "eV", [abs(E1 - N * eb), f + 1.1, f / 2], "E(N−1) − (N−1)·E_bulk."
@fam(20)
def _(r):
    g, A = r.choice([1.2, 1.5, 2.4]), r.choice([20, 30, 45]); d = 2 * g * A / 16.022; return f"A slab costs {d:.2f} eV more than bulk; its surface cell has area {A} Å². The surface energy is", d / 2 / A * 16.022, "J/m²", [d / A * 16.022, d / 2 / A, d / 4 / A * 16.022], "ΔE/2A; 1 eV/Å² = 16.02 J/m²."
@fam(20)
def _(r):
    p, E = r.choice([(300, 600), (500, 1000), (800, 1000)]), r.choice([.2, .3, .5]); v = exp(E / KB * (1 / p[0] - 1 / p[1])); return f"With activation energy {E} eV, raising T from {p[0]} to {p[1]} K multiplies the diffusion constant by", v, "", [exp(E / KB / p[1] - 0) if False else sqrt(v), p[1] / p[0], v * v], "Arrhenius law."
@fam(20)
def _(r):
    c, v, t = r.choice([1.6, 2.]), r.choice([4000, 6400, 8000]), r.choice([5, 10, 40]); return f"Kinetic estimate κ = Cv²τ/3 with C = {c}·10⁶ J/m³K, v = {v} m/s, τ = {t} ps:", c * 1e6 * v * v * t * 1e-12 / 3, "W/mK", [c * 1e6 * v * v * t * 1e-12, c * 1e6 * v * t * 1e-12 * 1e3, c * 1e6 * v * v * t * 1e-12 / 9], "Gray approximation in 3D."
@fam(20)
def _(r):
    v, t = r.choice([4000, 6400, 12000]), r.choice([5, 10, 50]); return f"A phonon with velocity {v} m/s and lifetime {t} ps has a mean free path of", v * t * 1e-3, "nm", [v * t * 1e-2, v / t, v * t * 1e-3 / 3], "Λ = vτ."
@fam(20)
def _(r):
    rc, T, a = r.choice([5, 6]), r.choice([1, 2]), r.choice([3.6, 5.43]); L = 4 * T * rc; return f"Force constants of a model with r_c = {rc} Å and {T} layer(s) extend to 2Tr_c. To avoid image overlap the supercell should exceed", L, "Å", [T * rc, 2 * T * rc, rc if T > 1 else 8 * rc], "Twice the range."
@fam(20)
def _(r):
    g, B, c = r.choice([1., 1.5, 2.]), r.choice([98, 140, 76]), r.choice([1.6, 3.4, 2.4]); return f"α = γC/3B with γ = {g}, C = {c}·10⁶ J/m³K, B = {B} GPa gives", g * c * 1e6 / 3 / B / 1e9 * 1e6, "× 10⁻⁶ K⁻¹", [g * c * 1e6 / B / 1e9 * 1e6, c * 1e6 / 3 / B / 1e9 * 1e6 / g + .1, g * c * 1e6 / 9 / B / 1e9 * 1e6], "Linear expansion of a cubic crystal."


# ---------------------------------------------------------------- 21
@fam(21)
def _(r):
    a, t = r.choice([(2.46, "graphene"), (3.16, "MoS₂"), (3.29, "WSe₂")]); th = r.choice([1.1, 2, 3, 5, 9.4]); return f"The moiré period of twisted bilayer {t} (a = {a} Å) at {th}° is", a / 2 / math.sin(math.radians(th / 2)), "Å", [a / math.sin(math.radians(th)) / 2, a / math.radians(th) ** 2 / 10, a * th], "a/[2 sin(θ/2)]."
@fam(21)
def _(r):
    th = r.choice([1.1, 2, 3, 5]); a, p, t = r.choice([(2.46, 4, "graphene"), (3.16, 6, "MoS₂")]); L = 1 / 2 / math.sin(math.radians(th / 2)); return f"About how many atoms are in the moiré cell of twisted bilayer {t} at {th}°?", float(round(p * L * L)), "", [float(round(p * L)), float(round(p * L * L / 2)), float(round(p * L * L * 4))], f"{p} atoms per primitive bilayer cell times (L/a)²."
@fam(21)
def _(r):
    k, rho, n = r.choice([(1.5, 4.58, "graphene"), (9.6, 18.5, "MoS₂"), (.9, 4.5, "h-BN")]); q = r.choice([.05, .1, .2]); return f"{n}: κ_b = {k} eV, ρ = {rho} amu/Å². The ZA frequency at q = {q} Å⁻¹ is", sqrt(k / rho) * q * q * 15.633, "THz", [sqrt(k / rho) * q * 15.633, k / rho * q * q * 15.633, sqrt(k / rho) * q * q], "√(κ_b/ρ) q² × 15.63 THz."
@fam(21)
def _(r):
    B, e, k = r.choice([200, 180, 110]), r.choice([.05, .1, .2, .5]), r.choice([1.5, 9.6]); qc = sqrt(2 * B / 16.022 * e / 100 / k); return f"A sheet with B₂D = {B} N/m and κ_b = {k} eV is compressed by {e} %. Flexural modes are imaginary below q_c =", qc, "Å⁻¹", [qc * qc, qc / sqrt(2), qc * 2], "√(2B|ε|/κ_b), with B in eV/Å² (divide by 16.02)."
@fam(21)
def _(r):
    B, e = r.choice([200, 180, 110]), r.choice([.1, .2, .5, 1]); return f"Biaxial strain of {e} % in a sheet with B₂D = {B} N/m gives a stress of", 2 * B * e / 100, "N/m", [B * e / 100, B * e / 100 / 2, 4 * B * e / 100], "σ = 2Bε."
@fam(21)
def _(r):
    a, b, n = r.choice([(352, 60, "graphene"), (132, 33, "MoS₂"), (291, 62, "h-BN")]); return f"{n}: C₁₁ = {a}, C₁₂ = {b} N/m. The 2D Young's modulus is", (a * a - b * b) / a, "N/m", [a - b, (a + b) / 2, a + b], "(C₁₁² − C₁₂²)/C₁₁."
@fam(21)
def _(r):
    a, b, n = r.choice([(352, 60, "graphene"), (132, 33, "MoS₂"), (291, 62, "h-BN"), (100, 20, "a model sheet")]); return f"{n}: C₁₁ = {a}, C₁₂ = {b} N/m. The Poisson ratio is", b / a, "", [a / b, b / (a + b), (a - b) / 2 / a], "C₁₂/C₁₁ for an isotropic sheet."
@fam(21)
def _(r):
    k, A, R = 1.5, 2.62, r.choice([3, 4, 5, 8, 10]); return f"Rolling graphene (κ_b = 1.5 eV, 2.62 Å²/atom) to radius {R} Å costs per atom", 1000 * k * A / 2 / R ** 2, "meV", [1000 * k * A / R ** 2, 1000 * k * A / 2 / R, 1000 * k / 2 / R ** 2], "κ_b A/2R²."
@fam(21)
def _(r):
    T, L, k = r.choice([300, 600]), r.choice([50, 100, 200]), 1.5; h = sqrt(KB * T / 16 / pi ** 3 / k) * L; return f"Harmonic rms height of a sheet, L√(k_BT/16π³κ_b), for L = {L} Å, T = {T} K, κ_b = 1.5 eV:", h, "Å", [h * h if abs(h - 1) > .05 else 3., h / 4, h * 4], "Grows in proportion to L."
@fam(21)
def _(r):
    s, h = r.choice([(340, 3.35), (180, 6.15), (270, 3.33)]); return f"A 2D modulus of {s} N/m with thickness {h} Å corresponds to a 3D modulus of", s / h * 10, "GPa", [s * h / 10, s / h, s / h * 100], "1 N/m per Å = 10 GPa."


# ---------------------------------------------------------------- 22
@fam(22)
def _(r):
    n, t, a = r.choice([2000, 11000, 50000]), r.choice([1, 5, 10]), r.choice([1e-7, 1e-6, 1e-5]); d = n * t * 1e6 * a / 86400; return f"{n} atoms, {t} ns, 1 fs steps, {a * 1e6:g} μs per atom and step: wall time", d, "days", [d / 24, d * 24, d * 10], "atoms × steps × time per atom-step."
@fam(22)
def _(r):
    n, a, d = r.choice([1000, 10000]), r.choice([1e-6, 1e-5]), 14; return f"In a 14-day job, {n} atoms at {a * 1e6:g} μs per atom-step and 1 fs steps reach", d * 86400 / n / a / 1e6, "ns", [d * 86400 / n / a / 1e3, d * 24 / n / a / 1e6, d * 86400 / n / a / 1e7], "Invert the cost formula."
@fam(22)
def _(r):
    n, h, k = r.choice([200, 300, 500]), r.choice([.25, .5, 1]), r.choice([4, 5, 10]); return f"{n} single points of {h} h each, {k} running at once: elapsed time", n * h / k, "h", [n * h, n / k if h != 1 else n, h * k], "Total time divided by parallel tasks."
@fam(22)
def _(r):
    n, b = r.choice([60, 70, 100, 240]), r.choice([5, 10, 20]); return f"{n} calculations, {b} per SLURM array task: number of array tasks", math.ceil(n / b), "", [n, n * b, math.ceil(n / b) + b], "Array 0 to (tasks − 1)."
@fam(22)
def _(r):
    k, m = r.choice([12, 16, 24]), r.choice([2, 3, 4]); return f"A primitive cell needs {k} × {k} × 1 k-points. A {m} × {m} × 1 supercell with the same density needs n × n × 1 with n =", k // m, "", [k, k * m, m if m != k // m else 1], "Divide by the supercell size."
@fam(22)
def _(r):
    p, m = r.choice([1, 2, 3, 6]), r.choice([4, 5, 6, 8]); return f"A monolayer cell has {p} atom{'s' if p > 1 else ''}. An in-plane {m} × {m} × 1 supercell contains", p * m * m, "atoms", [p * m, p * m ** 3, p + m * m], "p·m²."
@fam(22)
def _(r):
    e, s = r.choice([20, 40, 60]), r.choice([400, 1000, 2000]); return f"Force RMSE {e} meV/Å with a spread of {s} meV/Å: relative error", 100 * e / s, "%", [e / s, 100 * (e / s) ** 2, 100 * s / e], "RMSE divided by the standard deviation of the reference forces."
@fam(22)
def _(r):
    e, s = r.choice([100, 200, 300]), 1000; return f"Force RMSE {e} meV/Å, spread {s} meV/Å. The coefficient of determination R² is", 1 - (e / s) ** 2, "", [1 - e / s, (e / s) ** 2, sqrt(1 - e / s)], "R² = 1 − RMSE²/variance: it looks good even for mediocre forces."
@fam(22)
def _(r):
    E, h = r.choice([300, 400, 520]), 1.3; m = r.choice([230, 280, 400]); return f"The largest ENMAX is {m} eV. For variable-cell data, 1.3 × ENMAX is", 1.3 * m, "eV", [m, 2 * m, m / 1.3], "Reduces Pulay stress."
@fam(22)
def _(r):
    n, k = r.choice([10000, 100000]), r.choice([4, 5]); f = r.choice([50, 100]); return f"A {k}-model committee is evaluated only every {f} steps. The extra cost relative to one model is", 100 * k / f, "%", [100 * k, 100 / f, 100 * k * k / f], "Sparse uncertainty checks are cheap."


# ================================================================ assembly
def numeric(mod, need, seen):
    """Exactly `need` distinct calculation questions for a module, cycling through its families."""
    fams, out, rounds = F[mod], [], 0
    while len(out) < need:
        rounds += 1
        if rounds > 400:
            raise RuntimeError(f"module {mod}: only {len(out)} of {need} calculation questions")
        for k, f in enumerate(fams):
            if len(out) >= need:
                break
            rng = random.Random(mod * 100003 + k * 1009 + rounds * 7919)
            q, v, unit, wrong, ex = f(rng)
            if q in seen:
                continue
            opts, vals = [], []
            for x in [v] + list(wrong):
                s = fmt(x).replace("-", "−")
                s = s if not unit else f"{s} {unit}" if unit not in ("%", "×") else f"{s}{' %' if unit == '%' else '×'}"
                close = opts and isinstance(v, float) and not isinstance(x, str) and abs(x - v) < 0.04 * abs(v)
                if s in opts or close:
                    continue
                opts.append(s); vals.append(x)
            if len(opts) < 3:
                continue
            seen.add(q)
            out.append(("S", q, [(o, i == 0) for i, o in enumerate(opts)], ex))
    return out


def written(mod):
    out = []
    for line in (ROOT / "content" / "bank" / f"{mod:02d}.txt").read_text().splitlines():
        if not line.strip():
            continue
        p = line.split(";;")
        if p[0] not in "SM" or not p[-1].startswith(">") or len(p) < 5:
            raise SyntaxError(f"bank {mod:02d}: bad line: {line[:80]}")
        opts = [(o.lstrip("*"), o.startswith("*")) for o in p[2:-1]]
        n = sum(c for _, c in opts)
        if (p[0] == "S" and n != 1) or n < 1 or len({o for o, _ in opts}) != len(opts):
            raise SyntaxError(f"bank {mod:02d}: wrong number of right answers or repeated options: {line[:80]}")
        out.append((p[0], p[1], opts, p[-1][1:]))
    return out


def bank_markdown(mod, existing):
    w = written(mod)
    seen = {q for _, q, _, _ in w}
    if len(seen) != len(w):
        raise SyntaxError(f"bank {mod:02d}: repeated question")
    need = TARGET - existing - len(w)
    if need < 0:
        raise SyntaxError(f"bank {mod:02d}: {-need} questions too many")
    num = numeric(mod, need, seen)
    rng = random.Random(mod)

    def block(items):
        s = ""
        for typ, q, opts, ex in items:
            o = list(opts); rng.shuffle(o)
            s += f":::quiz {'single' if typ == 'S' else 'multi'}\n{q}\n" + "".join(f"- [{'x' if c else ' '}] {t}\n" for t, c in o) + f"> {ex}\n:::\n\n"
        return s

    half = (len(w) + 1) // 2
    md = f"## Question bank\n\n{len(w) + len(num)} more questions, {TARGET} in this module. Open a set, or mix them in the Practice Arena.\n\n"
    for title, items in ((f"Concepts, set 1 ({half} questions)", w[:half]), (f"Concepts, set 2 ({len(w) - half} questions)", w[half:]),
                         (f"Calculations ({len(num)} questions; a calculator helps)", num)):
        md += f":::answer {title}\n{block(items)}:::\n\n"
    return md
