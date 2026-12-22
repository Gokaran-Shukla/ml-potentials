# Cheat sheet

<p class="lede">The formulas of the course on one page.</p>

## Energy, forces, stress

| Quantity | Formula |
|---|---|
| Local decomposition | $E = \sum_i\varepsilon_i(\{\mathbf r_{ij},Z_j\}_{r_{ij}<r_c})$ |
| Forces | $\mathbf F_k = \sum_j\mathbf g_{kj}-\sum_i\mathbf g_{ik}$, $\mathbf g_{ij} = \partial E/\partial\mathbf r_{ij}$ |
| Stress | $\sigma_{\alpha\beta} = \frac1V\sum_{ij}g^\alpha_{ij}r^\beta_{ij}$; in 2D use $L_z\sigma$ |
| Heat current | $V\mathbf J = \sum_i\mathbf v_i\mathcal E_i+\sum_{ij}\mathbf r_{ij}(\mathbf g_{ji}\cdot\mathbf v_i)$ |
| Cosine cutoff | $\frac12[1+\cos(\pi r/r_c)]$ |
| Polynomial envelope | $1-\frac{(p+1)(p+2)}2x^p+p(p+2)x^{p+1}-\frac{p(p+1)}2x^{p+2}$ |
| Bessel basis | $\sqrt{2/r_c}\,\sin(n\pi r/r_c)/r$ |
| Angle derivative | $\partial\cos\theta/\partial\mathbf r_{ij} = (\hat{\mathbf r}_{ik}-\cos\theta\,\hat{\mathbf r}_{ij})/r_{ij}$ |

## Regression

| Method | Formula |
|---|---|
| Ridge | $c = (A^TA+\lambda I)^{-1}A^T\mathbf y$ |
| Gaussian process | $\bar\varepsilon_* = \mathbf k_*^T(K+\sigma^2)^{-1}\mathbf y$, $\mathrm{var} = k_{**}-\mathbf k_*^T(K+\sigma^2)^{-1}\mathbf k_*$ |
| Sparse GAP | $\boldsymbol\alpha = [K_{MM}+K_{Mn}\Sigma^{-1}K_{nM}]^{-1}K_{Mn}\Sigma^{-1}\mathbf y$ |
| Evidence | $\sigma_w^2 = |\bar{\mathbf w}|^2/\gamma$, $\sigma_v^2 = |\mathbf y-\Phi\bar{\mathbf w}|^2/(N_y-\gamma)$ |
| Extrapolation grade | $\gamma = \max_k|(\mathbf b^TA^{-1})_k|$ |
| Fine-tuning (linear) | $c = c_0+(A^TA+\lambda)^{-1}A^T(\mathbf y-Ac_0)$ |

## Representations

| Model | Core equation |
|---|---|
| ACSF | $G^2 = \sum_je^{-\eta(r_{ij}-R_s)^2}f_c$, $G^5 = 2^{1-\zeta}\sum_{j<k}(1+\lambda\cos\theta)^\zeta e^{-\eta(r_{ij}^2+r_{ik}^2)}f_cf_c$ |
| SOAP | $p_{nn'l} = \pi\sqrt{\frac8{2l+1}}\sum_mc^*_{nlm}c_{n'lm}$ |
| Addition theorem | $\sum_mY_{lm}(\hat a)Y^*_{lm}(\hat b) = \frac{2l+1}{4\pi}P_l(\hat a\cdot\hat b)$ |
| SNAP | $B_{j_1j_2j} = \mathbf u_{j_1}\otimes_{j_1j_2}^j\mathbf u_{j_2}:\mathbf u_j^*$ |
| MTP | $M_{\mu\nu} = \sum_jf_\mu(r_{ij})\mathbf r_{ij}^{\otimes\nu}$, contracted |
| ACE | $A_v = \sum_j\phi_v(\mathbf r_{ij})$, $B = \sum_{\mathbf m}\mathcal C_{\mathbf m}\prod_tA_{v_t}$ |
| DeepPot-SE | $\mathcal D = \frac1{N_c^2}\mathcal G^T\tilde{\mathcal R}\tilde{\mathcal R}^T\mathcal G_<$ |
| Message passing | $h_i' = U(h_i,\sum_jM(h_i,h_j,\mathbf r_{ij}))$ |
| Equivariant convolution | $m_i^{(l_3)} = \sum_jR(r_{ij})\,(h_j^{(l_1)}\otimes Y_{l_2}(\hat{\mathbf r}_{ij}))^{(l_3)}$ |
| MACE | $\mathbf B = \mathcal C\prod_{\xi=1}^\nu A_{l_\xi m_\xi}$, $m = \sum W\mathbf B$ |

## Two dimensions

| Quantity | Formula |
|---|---|
| Flexural phonon | $\rho\omega^2 = \sigma q^2+\kappa_bq^4$ |
| Critical wave vector under compression | $q_c = \sqrt{2B_{2D}|\epsilon|/\kappa_b}$ |
| Tube energy | $\Delta E/\text{atom} = \kappa_bA_{at}/2R^2$ |
| Interlayer dispersion | $-\pi C_6n/2z^4$ per atom; lost fraction $(z/r_c)^4$ |
| Moiré period | $a/[2\sin(\theta/2)]$ |
| LO–TO | 3D: constant at $\Gamma$; 2D: $\omega_{LO}^2-\omega_{TO}^2 = \mathcal Sq/(\epsilon_{ext}+r_{eff}q)$ |

## Units

$1$ eV/Å² $= 16.022$ N/m · $1$ eV/Å³ $= 160.218$ GPa · $\sqrt{\text{eV/Å}^2/\text{amu}} = 15.633$ THz · $e^2/4\pi\epsilon_0 = 14.400$ eV Å · $k_B = 8.617\times10^{-5}$ eV/K
