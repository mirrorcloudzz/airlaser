"""
Stage 2: Rigorous Fokker-Planck & open-system quantum field evolution solvers.

Implements FOUR independent, cross-verified solvers (with zero marginal-positive-P
approximations):
  1. Exact analytical s-ordered Fokker-Planck propagator (Wigner W, Husimi Q,
     Glauber-Sudarshan P) for arbitrary z-dependent linear medium profiles.
  2. Direct 2D pseudospectral RK4 Fokker-Planck PDE solver on (x, p), supporting
     BOTH linear amplification (independent PDE validation) AND Carmichael Vol. 1
     Ch. 7 nonlinear gain-saturated laser Fokker-Planck dynamics.
  3. Independent exact Fock-space GKSL (Lindblad) master equation solver for
     Hilbert-space ground-truth verification.
  4. Exact 4D doubled positive-P Ito SDE solver (retaining both alpha and beta*)
     plus a diagnostic routine quantifying the failure of the old marginalized
     positive-P approximation.
"""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp


@dataclass
class ChannelParams:
    """
    Exact linear Gaussian bosonic amplifier/attenuator channel parameters
    obtained by integrating the spatial GKSL / Fokker-Planck coefficients
    alpha_A(z), alpha_B(z), beta_disp(z), xi(z) over z in [0, L].
    """

    G: float                # Intensity gain G = exp(int (alpha_A - alpha_B) dz) > 0
    N_add: float            # Normal-ordered added noise photons >= max(0, G - 1)
    phi_rot: float = 0.0    # Dispersive phase rotation angle (rad)
    alpha_coh: complex = 0.0j  # Coherent displacement from pre-existing coherence rho_51^(p)

    def __post_init__(self) -> None:
        if self.G <= 0.0:
            raise ValueError(f"Intensity gain G must be positive, got {self.G}")
        cptp_floor = max(0.0, self.G - 1.0)
        if self.N_add < cptp_floor - 1.0e-12:
            raise ValueError(
                f"CPTP / Caves bound violated: N_add={self.N_add:.6e} < max(0, G-1)={cptp_floor:.6e}"
            )
        if self.N_add < cptp_floor:
            self.N_add = cptp_floor

    @property
    def kappa(self) -> complex:
        """Complex amplitude gain sqrt(G) * exp(i * phi_rot)."""
        return complex(np.sqrt(self.G) * np.exp(1j * self.phi_rot))

    @property
    def sigma_P(self) -> float:
        """Accumulated Glauber-Sudarshan P (s=+1) diffusion variance."""
        return self.N_add

    @property
    def sigma_W(self) -> float:
        """Accumulated Wigner (s=0) diffusion variance Sigma_0 = N_add - (G-1)/2."""
        return self.N_add - 0.5 * (self.G - 1.0)

    @property
    def sigma_Q(self) -> float:
        """Accumulated Husimi Q (s=-1) diffusion variance Sigma_-1 = N_add - (G-1) >= 0."""
        return max(0.0, self.N_add - (self.G - 1.0))

    @property
    def n_sp_eff(self) -> float:
        """Effective spontaneous-emission excess noise factor N_add / (G - 1) for G > 1."""
        if self.G <= 1.0:
            return float("nan")
        return self.N_add / (self.G - 1.0)


def integrate_spatial_channel(
    z_grid: np.ndarray,
    alpha_A: np.ndarray,
    alpha_B: np.ndarray,
    beta_disp: np.ndarray | None = None,
    xi_coh: np.ndarray | None = None,
) -> ChannelParams:
    """
    Integrate arbitrary spatially varying GKSL/Fokker-Planck coefficients over z_grid
    to obtain exact ChannelParams (G, N_add, phi_rot, alpha_coh).
    """
    z = np.asarray(z_grid, dtype=float)
    aA = np.asarray(alpha_A, dtype=float)
    aB = np.asarray(alpha_B, dtype=float)
    if np.any(aA < -1e-15) or np.any(aB < -1e-15):
        raise ValueError("alpha_A and alpha_B must be non-negative for GKSL CPTP evolution.")

    bD = np.zeros_like(z) if beta_disp is None else np.asarray(beta_disp, dtype=float)
    xi = np.zeros_like(z, dtype=complex) if xi_coh is None else np.asarray(xi_coh, dtype=complex)

    # Cumulative trapezoidal integration along z
    dz = np.diff(z)
    cum_g = np.zeros_like(z)
    cum_g[1:] = np.cumsum(0.5 * ((aA[:-1] - aB[:-1]) + (aA[1:] - aB[1:])) * dz)
    G_z = np.exp(cum_g)

    cum_phi = np.zeros_like(z)
    cum_phi[1:] = np.cumsum(0.5 * (bD[:-1] + bD[1:]) * dz)
    kappa_z = np.sqrt(G_z) * np.exp(1j * cum_phi)

    # N_add(L) = G(L) * int_0^L [alpha_A(z') / G(z')] dz'
    integrand_N = aA / G_z
    N_add = float(G_z[-1] * np.trapezoid(integrand_N, z))

    # alpha_coh(L) = kappa(L) * int_0^L [xi(z') / kappa(z')] dz'
    integrand_coh = xi / kappa_z
    alpha_coh = complex(kappa_z[-1] * np.trapezoid(integrand_coh, z))

    return ChannelParams(
        G=float(G_z[-1]),
        N_add=N_add,
        phi_rot=float(cum_phi[-1]),
        alpha_coh=alpha_coh,
    )


def uniform_channel(
    alpha_A: float,
    alpha_B: float,
    length: float,
    beta_disp: float = 0.0,
    xi_coh: complex = 0.0j,
) -> ChannelParams:
    """Exact closed-form ChannelParams for a spatially uniform medium of length L."""
    if alpha_A < 0.0 or alpha_B < 0.0:
        raise ValueError("alpha_A and alpha_B must be non-negative.")
    g0 = alpha_A - alpha_B
    G = float(np.exp(g0 * length))
    phi_rot = float(beta_disp * length)
    if abs(g0 * length) < 1.0e-12:
        N_add = float(alpha_A * length)
    else:
        N_add = float((alpha_A / g0) * (G - 1.0))

    rate_c = 0.5 * g0 + 1j * beta_disp
    if abs(rate_c * length) < 1.0e-12:
        alpha_coh = complex(xi_coh * length)
    else:
        alpha_coh = complex(xi_coh * (np.exp(rate_c * length) - 1.0) / rate_c)

    return ChannelParams(G=G, N_add=N_add, phi_rot=phi_rot, alpha_coh=alpha_coh)


def matched_gain_ideal_pia(ch: ChannelParams) -> ChannelParams:
    """
    Matched-gain ideal quantum-limited phase-insensitive amplifier (Caves 1982):
    same gain G and phase rotation phi_rot, zero coherent drive, minimal noise
    N_add = max(0, G - 1) (n_sp = 1, complete population inversion rho_11 = 0).
    """
    return ChannelParams(
        G=ch.G,
        N_add=max(0.0, ch.G - 1.0),
        phi_rot=ch.phi_rot,
        alpha_coh=0.0j,
    )


# ---------------------------------------------------------------------------
# 1. Exact Analytical s-Ordered Quasiprobability Distributions (Wigner & Q)
# ---------------------------------------------------------------------------

def _rot_matrix(phi: float) -> np.ndarray:
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s], [s, c]], dtype=float)


def gaussian_squeezed_moments(
    alpha_0: complex,
    r: float,
    ch: ChannelParams,
    squeeze_angle: float = 0.0,
) -> tuple[complex, np.ndarray]:
    """
    Exact output mean complex amplitude and Wigner (x, p) covariance matrix V_out
    for an input squeezed coherent state |alpha_0, r> = D(alpha_0) S(r) |0>,
    where S(r) = exp[(r/2)(a^2 - a^dag^2)] (r > 0 squeezes the x = Re(alpha) quadrature).
    """
    R_sq = _rot_matrix(squeeze_angle)
    V_in = R_sq @ np.diag([0.25 * np.exp(-2.0 * r), 0.25 * np.exp(2.0 * r)]) @ R_sq.T

    R_ch = _rot_matrix(ch.phi_rot)
    V_out = ch.G * (R_ch @ V_in @ R_ch.T) + 0.5 * ch.sigma_W * np.eye(2)
    mean_out = ch.kappa * complex(alpha_0) + ch.alpha_coh
    return mean_out, V_out


def evaluate_gaussian_s_dist(
    X: np.ndarray,
    P: np.ndarray,
    mean_alpha: complex,
    V_wigner: np.ndarray,
    s: float = 0.0,
) -> np.ndarray:
    """
    Evaluate an exact normalized 2D Gaussian s-ordered quasiprobability distribution
    W(x, p; s) on mesh (X, P):
      s =  0  -> Wigner function W(x, p)      (covariance V = V_wigner)
      s = -1  -> Husimi Q function Q(x, p)    (covariance V = V_wigner + (1/4) I_2)
      s = +1  -> Glauber-Sudarshan P(x, p)    (covariance V = V_wigner - (1/4) I_2, when > 0)
    """
    V_s = V_wigner - 0.25 * s * np.eye(2)
    eigs = np.linalg.eigvalsh(V_s)
    if np.min(eigs) <= 0.0:
        raise ValueError(
            f"s-ordered distribution with s={s} is singular/non-Gaussian "
            f"(min covariance eigenvalue = {np.min(eigs):.4e} <= 0)."
        )
    detV = float(np.linalg.det(V_s))
    invV = np.linalg.inv(V_s)
    dx = X - mean_alpha.real
    dp = P - mean_alpha.imag
    quad = invV[0, 0] * dx * dx + 2.0 * invV[0, 1] * dx * dp + invV[1, 1] * dp * dp
    return np.exp(-0.5 * quad) / (2.0 * np.pi * np.sqrt(detV))


def evaluate_cat_s_dist(
    X: np.ndarray,
    P: np.ndarray,
    gamma: float,
    ch: ChannelParams,
    s: float = 0.0,
) -> np.ndarray:
    """
    Exact closed-form s-ordered quasiprobability distribution W(alpha; s)
    (s=0: Wigner, s=-1: Husimi Q, s=+1: P when N_add > 0) of an amplified even
    Schrodinger cat state |psi_cat> = N (|gamma> + |-gamma>), gamma real.

    Derived directly from the characteristic-function solution of the exact
    Fokker-Planck equation:
        v_s = (1 - s) / 2 + N_add
        W_out(alpha; s) = (N^2 / (pi * v_s)) * {
            exp(-|a_tilde - gamma_bar|^2 / v_s)
          + exp(-|a_tilde + gamma_bar|^2 / v_s)
          + 2 * exp[-2*gamma^2 * (1 - G / (2 * v_s))]
              * exp(-|a_tilde|^2 / v_s)
              * cos[(2*sqrt(G)*gamma / v_s) * Im(exp(-i*phi_rot) * a_tilde)]
        }
    """
    v_s = 0.5 * (1.0 - s) + ch.N_add
    if v_s <= 0.0:
        raise ValueError(f"v_s = {v_s} <= 0: distribution is singular for s={s}, N_add={ch.N_add}.")

    norm_sq = 1.0 / (2.0 * (1.0 + np.exp(-2.0 * gamma * gamma)))
    alpha = X + 1j * P
    a_tilde = alpha - ch.alpha_coh
    gamma_bar = ch.kappa * gamma

    term_plus = np.exp(-np.abs(a_tilde - gamma_bar) ** 2 / v_s)
    term_minus = np.exp(-np.abs(a_tilde + gamma_bar) ** 2 / v_s)

    vis_exp = -2.0 * (gamma ** 2) * (1.0 - ch.G / (2.0 * v_s))
    a_rot_im = np.imag(np.exp(-1j * ch.phi_rot) * a_tilde)
    fringe_arg = (2.0 * np.sqrt(ch.G) * gamma / v_s) * a_rot_im
    term_int = 2.0 * np.exp(vis_exp) * np.exp(-np.abs(a_tilde) ** 2 / v_s) * np.cos(fringe_arg)

    return (norm_sq / (np.pi * v_s)) * (term_plus + term_minus + term_int)


# ---------------------------------------------------------------------------
# 2. Direct 2D Numerical Fokker-Planck PDE Solver (Linear & Saturated Laser FP)
# ---------------------------------------------------------------------------

def solve_fokker_planck_2d_pde(
    W0: np.ndarray,
    x_grid: np.ndarray,
    p_grid: np.ndarray,
    z_max: float,
    alpha_A: float,
    alpha_B: float,
    beta_disp: float = 0.0,
    xi_coh: complex = 0.0j,
    s: float = 0.0,
    n_sat: float | None = None,
    n_steps: int = 200,
) -> tuple[np.ndarray, float]:
    """
    Directly integrate the 2D s-ordered Fokker-Planck PDE in (x, p) using a
    pseudospectral FFT spatial discretization + classical 4th-order Runge-Kutta:

        dW/dz = -d_x(mu_x * W) - d_p(mu_p * W) + (1/4) * (d_x^2 + d_p^2)(D_s * W)

    where, with optional Carmichael Vol. 1 Ch. 7 gain saturation (n_sat):
        sat(r^2) = 1 / (1 + (x^2 + p^2) / n_sat)   (or 1 when n_sat is None)
        g0 = (alpha_A - alpha_B) * sat
        bD = beta_disp * sat
        D_s = ((1 + s)/2 * alpha_A + (1 - s)/2 * alpha_B) * sat
        mu_x = 0.5 * g0 * x - bD * p + Re(xi_coh)
        mu_p = 0.5 * g0 * p + bD * x + Im(xi_coh)

    Returns (W_final, normalization_integral).
    """
    nx = len(x_grid)
    np_ = len(p_grid)
    dx = float(x_grid[1] - x_grid[0])
    dp = float(p_grid[1] - p_grid[0])
    X, P = np.meshgrid(x_grid, p_grid, indexing="ij")

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    kp = 2.0 * np.pi * np.fft.fftfreq(np_, d=dp)
    KX, KP = np.meshgrid(kx, kp, indexing="ij")
    K2 = KX * KX + KP * KP
    iKX = 1j * KX
    iKP = 1j * KP

    if n_sat is None:
        sat = np.ones_like(X)
    else:
        sat = 1.0 / (1.0 + (X * X + P * P) / float(n_sat))

    g0 = (alpha_A - alpha_B) * sat
    bD = beta_disp * sat
    D_s = (0.5 * (1.0 + s) * alpha_A + 0.5 * (1.0 - s) * alpha_B) * sat

    mu_x = 0.5 * g0 * X - bD * P + np.real(xi_coh)
    mu_p = 0.5 * g0 * P + bD * X + np.imag(xi_coh)

    def rhs(W: np.ndarray) -> np.ndarray:
        fx_hat = np.fft.fft2(mu_x * W)
        fp_hat = np.fft.fft2(mu_p * W)
        diff_hat = np.fft.fft2(D_s * W)
        dW_hat = -iKX * fx_hat - iKP * fp_hat - 0.25 * K2 * diff_hat
        return np.fft.ifft2(dW_hat).real

    # Enforce strict RK4 spectral CFL stability for both advection and diffusion
    kx_max = float(np.max(np.abs(kx)))
    kp_max = float(np.max(np.abs(kp)))
    lambda_adv = float(np.max(np.abs(mu_x))) * kx_max + float(np.max(np.abs(mu_p))) * kp_max
    lambda_diff = 0.25 * float(np.max(np.abs(D_s))) * (kx_max ** 2 + kp_max ** 2)
    # Classical RK4 stability boundary is ~2.785 along real axis and ~2.828 along imag axis;
    # keep spectral radius * dz <= 1.2 for generous safety margin and high accuracy.
    min_steps = int(np.ceil(z_max * (lambda_adv + lambda_diff) / 1.2))
    eff_steps = max(n_steps, min_steps, 1)

    W = np.array(W0, dtype=float, copy=True)
    dz = z_max / eff_steps
    for _ in range(eff_steps):
        k1 = rhs(W)
        k2 = rhs(W + 0.5 * dz * k1)
        k3 = rhs(W + 0.5 * dz * k2)
        k4 = rhs(W + dz * k3)
        W = W + (dz / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    norm_val = float(np.sum(W) * dx * dp)
    return W, norm_val


# ---------------------------------------------------------------------------
# 3. Independent Exact Fock-Space GKSL Master Equation Solver
# ---------------------------------------------------------------------------

def _fock_annihilation(n_dim: int) -> np.ndarray:
    a = np.zeros((n_dim, n_dim), dtype=complex)
    for n in range(1, n_dim):
        a[n - 1, n] = np.sqrt(float(n))
    return a


def fock_coherent_ket(alpha: complex, n_dim: int) -> np.ndarray:
    """Truncated Fock-basis coherent state |alpha>."""
    ket = np.zeros(n_dim, dtype=complex)
    val = np.exp(-0.5 * abs(alpha) ** 2)
    ket[0] = val
    for n in range(1, n_dim):
        val = val * alpha / np.sqrt(float(n))
        ket[n] = val
    return ket


def fock_squeezed_coherent_ket(alpha_0: complex, r: float, n_dim: int) -> np.ndarray:
    """
    Truncated Fock-basis squeezed coherent state D(alpha_0) S(r) |0>,
    with S(r) = exp[(r/2)(a^2 - a^dag^2)] (r > 0 squeezes Re(alpha)).
    """
    from scipy.linalg import expm

    a = _fock_annihilation(n_dim)
    ad = a.conj().T
    S_op = expm(0.5 * r * (a @ a - ad @ ad))
    D_op = expm(alpha_0 * ad - np.conj(alpha_0) * a)
    vac = np.zeros(n_dim, dtype=complex)
    vac[0] = 1.0
    ket = D_op @ (S_op @ vac)
    return ket / np.linalg.norm(ket)


def fock_cat_ket(gamma: float, n_dim: int) -> np.ndarray:
    """Truncated Fock-basis even cat state N(|gamma> + |-gamma>)."""
    ket = fock_coherent_ket(gamma, n_dim) + fock_coherent_ket(-gamma, n_dim)
    return ket / np.linalg.norm(ket)


def solve_fock_gksl_master_eq(
    rho0: np.ndarray,
    z_max: float,
    alpha_A: float,
    alpha_B: float,
    beta_disp: float = 0.0,
    xi_coh: complex = 0.0j,
) -> tuple[np.ndarray, float, float]:
    """
    Directly integrate the GKSL master equation in the Fock basis:
        d rho / dz = i * beta_disp * [a^dag a, rho]
                     + [xi * a^dag - xi^* * a, rho]
                     + alpha_A * D[a^dag](rho) + alpha_B * D[a](rho)

    Returns (rho_final, trace_error, min_eigenvalue).
    """
    n_dim = rho0.shape[0]
    a = _fock_annihilation(n_dim)
    ad = a.conj().T
    n_op = ad @ a
    aa_d = a @ ad

    H_eff_pref = 1j * beta_disp * n_op + xi_coh * ad - np.conj(xi_coh) * a

    def rhs(_z: float, y: np.ndarray) -> np.ndarray:
        rho = (y[: n_dim * n_dim] + 1j * y[n_dim * n_dim :]).reshape(n_dim, n_dim)
        drho = H_eff_pref @ rho - rho @ H_eff_pref
        if alpha_A != 0.0:
            drho += alpha_A * (ad @ rho @ a - 0.5 * (aa_d @ rho + rho @ aa_d))
        if alpha_B != 0.0:
            drho += alpha_B * (a @ rho @ ad - 0.5 * (n_op @ rho + rho @ n_op))
        return np.concatenate([drho.real.ravel(), drho.imag.ravel()])

    y0 = np.concatenate([rho0.real.ravel(), rho0.imag.ravel()])
    sol = solve_ivp(
        rhs,
        (0.0, z_max),
        y0,
        method="DOP853",
        rtol=1.0e-9,
        atol=1.0e-11,
    )
    if not sol.success:
        raise RuntimeError(f"Fock GKSL solver failed: {sol.message}")

    yf = sol.y[:, -1]
    rho_f = (yf[: n_dim * n_dim] + 1j * yf[n_dim * n_dim :]).reshape(n_dim, n_dim)
    rho_f = 0.5 * (rho_f + rho_f.conj().T)
    trace_err = float(abs(np.trace(rho_f) - 1.0))
    min_eig = float(np.min(np.linalg.eigvalsh(rho_f)))
    return rho_f, trace_err, min_eig


# ---------------------------------------------------------------------------
# 4. Exact 4D Doubled Positive-P Ito SDE Solver + Old Marginal-P Diagnostic
# ---------------------------------------------------------------------------

def sample_canonical_positive_p_coherent(
    alpha_0: complex,
    n_traj: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact samples (alpha, beta) from the canonical positive-P distribution of
    a coherent state |alpha_0>:
        P(alpha, beta^*) = (1 / (4*pi^2)) * exp(-|alpha - beta|^2 / 4)
                                          * exp(-|(alpha + beta)/2 - alpha_0|^2)
    Using exact independent Gaussian variables u = (alpha + beta)/2 ~ CN(alpha_0, 1)
    and v = (alpha - beta)/2 ~ CN(0, 1), so alpha = u + v, beta = u - v.
    """
    u = alpha_0 + (rng.standard_normal(n_traj) + 1j * rng.standard_normal(n_traj)) / np.sqrt(2.0)
    v = (rng.standard_normal(n_traj) + 1j * rng.standard_normal(n_traj)) / np.sqrt(2.0)
    alpha = u + v
    beta = u - v
    return alpha, beta


def sample_exact_positive_p_squeezed(
    alpha_0: complex,
    r: float,
    n_traj: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact samples (alpha, beta) from the canonical positive-P distribution of a
    squeezed coherent state |alpha_0, r> = D(alpha_0) exp[(r/2)(a^2 - a^dag^2)] |0>.

    Because P(alpha, beta^*) = (1/(4*pi)) * exp(-|v|^2) * Q(u), where
    u = (alpha + beta)/2 and v = (alpha - beta)/2 with Jacobian d^2a d^2b = 4 d^2u d^2v:
      - v_r, v_i ~ N(0, 1/2) independent
      - u_r ~ N(Re(alpha_0), (1 + exp(-2r))/4)
      - u_i ~ N(Im(alpha_0), (1 + exp(+2r))/4)
    Then alpha = u + v, beta = u - v.
    This preserves ALL exact normally ordered moments E[(beta^*)^m alpha^n]!
    """
    std_ur = np.sqrt(0.25 * (1.0 + np.exp(-2.0 * r)))
    std_ui = np.sqrt(0.25 * (1.0 + np.exp(2.0 * r)))
    u = (alpha_0.real + std_ur * rng.standard_normal(n_traj)) + 1j * (
        alpha_0.imag + std_ui * rng.standard_normal(n_traj)
    )
    v = (rng.standard_normal(n_traj) + 1j * rng.standard_normal(n_traj)) / np.sqrt(2.0)
    return u + v, u - v


def evolve_positive_p_4d_sde(
    alpha_init: np.ndarray,
    beta_init: np.ndarray,
    ch: ChannelParams,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact analytical-step solution of the 4D doubled positive-P Ito SDE for the
    linear GKSL amplifier channel:
        d alpha  = [(g0/2 + i*beta_disp)*alpha  + xi] dz + sqrt(alpha_A) d zeta(z)
        d beta^* = [(g0/2 - i*beta_disp)*beta^* + xi^*] dz + sqrt(alpha_A) d zeta^*(z)
    Because the P-function diffusion is isotropic and positive semi-definite
    (D_P = alpha_A >= 0), the accumulated complex Gaussian noise is identical
    (complex conjugate pair) for alpha and beta^*, with E[|Z|^2] = N_add.
    """
    n_traj = len(alpha_init)
    noise = np.sqrt(0.5 * ch.N_add) * (
        rng.standard_normal(n_traj) + 1j * rng.standard_normal(n_traj)
    )
    alpha_out = ch.kappa * alpha_init + ch.alpha_coh + noise
    beta_out = ch.kappa * beta_init + ch.alpha_coh + noise
    return alpha_out, beta_out


def positive_p_moments(alpha: np.ndarray, beta: np.ndarray) -> dict[str, float]:
    """
    Compute exact normally ordered photon-number and quadrature moments from
    4D positive-P trajectories using <a^dag^m a^n> = Re E[(beta^*)^m alpha^n],
    AND contrast with the erroneous marginalized diagonal estimator (beta -> alpha).
    """
    bs = np.conj(beta)
    # Exact 4D positive-P moments
    n1_exact = float(np.mean(bs * alpha).real)
    n2_norm_exact = float(np.mean((bs ** 2) * (alpha ** 2)).real)
    var_n_exact = n2_norm_exact + n1_exact - n1_exact ** 2
    qm_exact = var_n_exact / n1_exact - 1.0 if n1_exact > 0 else 0.0

    # Quadrature X = (a + a^dag)/2: <X> = Re E[(alpha + beta^*)/2],
    # <X^2> = 1/4 + (1/4) E[alpha^2 + (beta^*)^2 + 2 beta^* alpha]
    mean_x_exact = float(np.mean(0.5 * (alpha + bs)).real)
    x2_exact = 0.25 + 0.25 * float(np.mean(alpha ** 2 + bs ** 2 + 2.0 * bs * alpha).real)
    var_x_exact = x2_exact - mean_x_exact ** 2

    # Erroneous marginalized diagonal estimator (replaces beta* -> alpha*)
    n1_marg = float(np.mean(np.abs(alpha) ** 2))
    n2_norm_marg = float(np.mean(np.abs(alpha) ** 4))
    var_n_marg = n2_norm_marg + n1_marg - n1_marg ** 2
    qm_marg = var_n_marg / n1_marg - 1.0 if n1_marg > 0 else 0.0
    var_x_marg = 0.25 + float(np.var(alpha.real))

    return {
        "mean_n_exact": n1_exact,
        "var_n_exact": var_n_exact,
        "Q_M_exact": qm_exact,
        "var_X_exact": var_x_exact,
        "mean_n_marginal_BUG": n1_marg,
        "var_n_marginal_BUG": var_n_marg,
        "Q_M_marginal_BUG": qm_marg,
        "var_X_marginal_BUG": var_x_marg,
    }
