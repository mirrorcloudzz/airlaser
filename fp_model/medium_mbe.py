"""
Stage 1: Microscopic six-level (neutral |0> + five-level N2+ |1>-|5>) optical Bloch
+ ADK tunneling ionization solver reproducing Li et al., Opt. Lett. 45, 6587 (2020)
and its Supplement 1 (Eqs. S3-S27, S30, Table S1).

Exact ab-initio DVR Franck-Condon branching ratios:
    F_00 = -1
    F_11 = 0.55825 (X^2 Sigma_g^+, v=0)
    F_22 = 0.05305 (A^2 Pi_u, v=0)
    F_33 = 0.06259 (A^2 Pi_u, v=1)
    F_44 = 0.05202 (A^2 Pi_u, v=2)
    F_55 = 0.17885 (B^2 Sigma_u^+, v=0)
    F_other = 1 - sum_{i=1}^5 F_ii = 0.09524 (higher vibronic spectator levels)

Extracts the microscopic non-equilibrium medium parameters (rho_11, rho_55,
rho_51^(p), excess spontaneous-emission noise factor n_sp = rho_55/(rho_55 - rho_11),
spatial gain rate alpha_A, absorption rate alpha_B, dispersive coefficient beta_disp,
and coherent drive xi) that directly drive Stage 2's Fokker-Planck equation.
"""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

from .params import HBAR, EPS0, N2PlusParams


@dataclass
class MediumSolution:
    """Output of Stage 1 six-level N2 / N2+ density-matrix dynamics."""

    t: np.ndarray                 # Time grid (s)
    E_pump: np.ndarray            # Effective pump field envelope E_p(t) (V/m)
    rho_00: np.ndarray            # Neutral N2 population
    rho_other: np.ndarray         # Spectator higher-vibrational N2+ population
    rho_ion: np.ndarray           # Shape (len(t), 5, 5), 5-level N2+ density matrix
    trace_error: float            # Max |rho_00 + rho_other + Tr(rho_ion) - 1|
    hermiticity_error: float      # Max ||rho_ion - rho_ion^\dagger||
    min_eigenvalue: float         # Minimum eigenvalue of rho_ion over all t

    # Extracted effective medium parameters at t_seed_eval
    t_eval: float
    rho_11_seed: float
    rho_55_seed: float
    rho_51_seed: complex
    total_ion_fraction: float     # 1 - rho_00(t_eval) (~10% at nominal pump)
    subspace_ion_fraction: float  # Tr(rho_ion(t_eval)) (~9.05% at nominal pump)
    inversion: float              # w = rho_55 - rho_11
    n_sp: float                   # Spontaneous emission excess noise factor rho_55 / w
    alpha_A: float                # Spatial emission/gain rate (m^-1)
    alpha_B: float                # Spatial absorption rate (m^-1)
    net_gain_coeff: float         # g_0 = alpha_A - alpha_B (m^-1)
    single_pass_gain_L: float     # G(L) = exp(g_0 * L_medium) at Table S1 L=0.01 mm
    beta_disp: float              # Dispersive phase shift per unit length (rad/m)
    xi_coh: complex               # Coherent displacement rate per unit length (m^-1)


def pump_envelope(
    t: np.ndarray | float,
    params: N2PlusParams,
    pump_scale: float = 1.0,
) -> np.ndarray | float:
    """
    Effective pump field envelope from Eq. (S26) of Li et al. (2020):
        E_p(t) = pump_scale * E_pump_eff * exp(-((t - tau_p) / (sqrt(2) * tau_pulse))^2)
    """
    return pump_scale * params.E_pump_eff * np.exp(
        -((t - params.tau_p) / (np.sqrt(2.0) * params.tau_pulse)) ** 2
    )


def tunneling_rate(
    E_field: np.ndarray | float,
    params: N2PlusParams,
    W0_scale: float = 1.0,
) -> np.ndarray | float:
    """ADK-like tunneling ionization rate W(t) from Eq. (6) / Eq. (S3)."""
    E_abs = np.abs(E_field)
    E_crit = params.E_crit_tunnel
    threshold = 1.0e-3 * params.E_pump_eff
    if np.ndim(E_abs) == 0:
        if E_abs < threshold:
            return 0.0
        return float(W0_scale * params.W_0 * np.exp(-E_crit / E_abs))
    out = np.zeros_like(E_abs, dtype=float)
    mask = E_abs >= threshold
    out[mask] = W0_scale * params.W_0 * np.exp(-E_crit / E_abs[mask])
    return out


def solve_n2plus_medium(
    params: N2PlusParams | None = None,
    t_span: tuple[float, float] = (0.0, 260.0e-15),
    n_points: int = 521,
    include_A_states: bool = True,
    include_pump_XB: bool = True,
    include_collision: bool = True,
    include_decay: bool = True,
    pump_scale: float = 1.0,
    W0_scale: float = 1.0,
    t_seed_eval: float | None = None,
    detuning_391: float = 0.0,
) -> MediumSolution:
    """
    Integrate the six-level N2 / N2+ optical Bloch equations with exact ab-initio
    DVR branching ratios F_ii (Eqs. S3-S21, S30 of Li et al., Opt. Lett. 45, 6587 (2020)).

    In the pump rotating frame:
        H_rot / hbar = diag(0, -Delta_2, -Delta_3, -Delta_4, -Delta_5p)
                       - 0.5 * Omega_p(t) * (|2><1| + |3><1| + |4><1| + H.c.)
                       - 0.5 * Omega_f(t) * (|5><1| + |1><5|)

    Parameters
    ----------
    include_A_states : bool
        Controls the post-ionization population redistribution mechanism (PPRM)
        via X^2 Sigma_g^+ <-> A^2 Pi_u coupling. Setting False reproduces the
        no-PPRM ablation (Li et al. Fig. 2(a)), where rho_55 < rho_11 (no gain).
    include_pump_XB : bool
        Includes off-resonant pump coupling Omega_f between |1> and |5>.
    include_collision : bool
        Includes collisional dephasing Gamma = 0.042 rad/ps (Table S1).
    include_decay : bool
        Includes radiative decays Gamma_a, Gamma_b (Table S1).
    pump_scale : float
        Multiplier for pump electric field amplitude (intensity scales as pump_scale^2).
    W0_scale : float
        Multiplier for tunneling ionization prefactor W_0.
    t_seed_eval : float, optional
        Time at which to sample the prepared ionic state for Stage 2.
        Defaults to params.tau_s (213 fs, Table S1).
    detuning_391 : float
        Detuning Delta = omega - omega_{51} (rad/s) of the amplified 391-nm mode
        relative to the B^2 Sigma_u^+(v=0) -> X^2 Sigma_g^+(v=0) resonance.
    """
    if params is None:
        params = N2PlusParams()

    F = np.asarray(params.branching_ratios, dtype=float)
    F_sum = float(np.sum(F))
    if F_sum > 1.0 + 1.0e-12:
        raise ValueError(f"Sum of branching ratios {F_sum} exceeds 1.")
    F_other = max(0.0, 1.0 - F_sum)

    diag_rot = np.array([
        0.0,
        -params.Delta_2,
        -params.Delta_3,
        -params.Delta_4,
        -params.Delta_5p,
    ], dtype=float)

    gam_pop = np.array([
        0.0,
        params.Gamma_a if include_decay else 0.0,
        params.Gamma_a if include_decay else 0.0,
        params.Gamma_a if include_decay else 0.0,
        params.Gamma_b if include_decay else 0.0,
    ], dtype=float)
    gam_coll = params.Gamma_coll if include_collision else 0.0

    # Precompute off-diagonal coherence decay matrix (Eqs. S8-S21)
    dephase_mat = np.zeros((5, 5), dtype=float)
    for i in range(5):
        for j in range(5):
            if i != j:
                dephase_mat[i, j] = 0.5 * (gam_pop[i] + gam_pop[j]) + gam_coll

    t_eval_grid = np.linspace(t_span[0], t_span[1], n_points)
    if t_seed_eval is None:
        t_seed_eval = params.tau_s

    # Pack state: [rho_00 (1), rho_other (1), Re(rho_ion) (25), Im(rho_ion) (25)] -> 52 floats
    y0 = np.zeros(52, dtype=float)
    y0[0] = 1.0

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        rho_00 = y[0]
        rho = y[2:27].reshape(5, 5) + 1j * y[27:52].reshape(5, 5)

        Ep = pump_envelope(t, params, pump_scale=pump_scale)
        W = tunneling_rate(Ep, params, W0_scale=W0_scale)

        Omega_p = (params.P_A * Ep / HBAR) if include_A_states else 0.0
        Omega_f = (params.P_B * Ep / HBAR) if include_pump_XB else 0.0

        H = np.diag(diag_rot).astype(complex)
        if Omega_p != 0.0:
            cA = -0.5 * Omega_p
            H[1:4, 0] = cA
            H[0, 1:4] = cA
        if Omega_f != 0.0:
            cB = -0.5 * Omega_f
            H[4, 0] = cB
            H[0, 4] = cB

        drho = -1j * (H @ rho - rho @ H)

        # Trace-preserving ADK tunneling ionization source T (F_00 = -1)
        drho_00 = -W * rho_00
        drho_other = F_other * W * rho_00
        for idx in range(5):
            drho[idx, idx] += F[idx] * W * rho_00

        # Radiative decay + collisional dephasing L*rho (Eqs. S3-S21)
        if include_decay:
            for idx in range(1, 5):
                g_d = gam_pop[idx]
                drho[0, 0] += g_d * rho[idx, idx]
                drho[idx, idx] -= g_d * rho[idx, idx]
        drho -= dephase_mat * rho

        dy = np.empty(52, dtype=float)
        dy[0] = drho_00
        dy[1] = drho_other
        dy[2:27] = drho.real.ravel()
        dy[27:52] = drho.imag.ravel()
        return dy

    sol = solve_ivp(
        rhs,
        t_span,
        y0,
        method="DOP853",
        t_eval=t_eval_grid,
        rtol=1.0e-10,
        atol=1.0e-13,
        max_step=0.5e-15,
    )
    if not sol.success:
        raise RuntimeError(f"Stage 1 MBE solver failed: {sol.message}")

    rho_00_arr = sol.y[0]
    rho_other_arr = sol.y[1]
    rho_ion_arr = (
        sol.y[2:27].T.reshape(-1, 5, 5) + 1j * sol.y[27:52].T.reshape(-1, 5, 5)
    )
    Ep_arr = pump_envelope(sol.t, params, pump_scale=pump_scale)

    # Strict physical checks: total probability conservation, Hermiticity, positivity
    traces = rho_00_arr + rho_other_arr + np.real(np.trace(rho_ion_arr, axis1=1, axis2=2))
    trace_err = float(np.max(np.abs(traces - 1.0)))
    herm_err = float(np.max(np.abs(rho_ion_arr - np.conj(np.swapaxes(rho_ion_arr, 1, 2)))))
    eigs = np.linalg.eigvalsh(0.5 * (rho_ion_arr + np.conj(np.swapaxes(rho_ion_arr, 1, 2))))
    min_eig = float(np.min(eigs))

    # Sample prepared medium at t_seed_eval
    idx_s = int(np.argmin(np.abs(sol.t - t_seed_eval)))
    rho_at_seed = rho_ion_arr[idx_s]
    tot_ion = float(1.0 - rho_00_arr[idx_s])
    sub_ion = float(np.real(np.trace(rho_at_seed)))

    rho_11_s = float(np.real(rho_at_seed[0, 0]))
    rho_55_s = float(np.real(rho_at_seed[4, 4]))
    # Pump-induced coherence transformed into 391-nm frame
    rho_51_s = complex(
        rho_at_seed[4, 0] * np.exp(1j * (params.omega_3 + detuning_391 - params.omega_p) * sol.t[idx_s])
    )

    inversion = rho_55_s - rho_11_s
    n_sp = float(rho_55_s / inversion) if inversion > 0.0 else float("inf")

    sigma_eff = params.stimulated_cross_section(detuning_391=detuning_391)
    alpha_A = float(sigma_eff * params.n_density * rho_55_s)
    alpha_B = float(sigma_eff * params.n_density * rho_11_s)
    net_gain = alpha_A - alpha_B
    G_L = float(np.exp(net_gain * params.L_medium))
    beta_disp = float((detuning_391 / (2.0 * params.gamma_perp_391)) * net_gain)
    P_B_eff = params.P_B * np.cos(params.theta_align)
    xi_coh = complex(
        (1j / (2.0 * params.E_vac_seed))
        * (2.0 * np.pi * params.n_density * P_B_eff / (EPS0 * params.lambda_51))
        * rho_51_s
    )

    return MediumSolution(
        t=sol.t,
        E_pump=Ep_arr,
        rho_00=rho_00_arr,
        rho_other=rho_other_arr,
        rho_ion=rho_ion_arr,
        trace_error=trace_err,
        hermiticity_error=herm_err,
        min_eigenvalue=min_eig,
        t_eval=float(sol.t[idx_s]),
        rho_11_seed=rho_11_s,
        rho_55_seed=rho_55_s,
        rho_51_seed=rho_51_s,
        total_ion_fraction=tot_ion,
        subspace_ion_fraction=sub_ion,
        inversion=inversion,
        n_sp=n_sp,
        alpha_A=alpha_A,
        alpha_B=alpha_B,
        net_gain_coeff=net_gain,
        single_pass_gain_L=G_L,
        beta_disp=beta_disp,
        xi_coh=xi_coh,
    )
