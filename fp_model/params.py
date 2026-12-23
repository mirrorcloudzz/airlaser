"""
Physical constants and exact N2+ air-laser parameters from Li et al.,
Opt. Lett. 45, 6587 (2020) and its Supplement 1 (Table S1 & Eq. S30).
"""

from dataclasses import dataclass, field
import numpy as np

# Fundamental SI constants (matching Table S1 precision; exact CODATA values)
HBAR = 1.054571817e-34        # J*s
C_LIGHT = 2.99792458e8        # m/s
EPS0 = 8.8541878128e-12       # F/m
E_CHARGE = 1.602176634e-19    # C
M_ELECTRON = 9.1093837015e-31 # kg


@dataclass
class N2PlusParams:
    """
    Microscopic parameters for the six-level (neutral |0> + five-level N2+ |1>-|5>)
    air-laser system from Li et al., Opt. Lett. 45, 6587 (2020), Supplement 1.
    """

    # Pump and seed peak intensities (W/m^2)
    # Table S1: A_p = 1.5523e14 W/cm^2 = 1.5523e18 W/m^2
    #           A_s = 2.2e8 W/cm^2     = 2.2e12 W/m^2
    I_pump: float = 1.5523e18
    I_seed: float = 2.2e12

    # Molecular orientation angle theta = pi/4 relative to linear laser polarization
    # (Supplement 1, p. 3: equal projection cos(pi/4) = sin(pi/4) = 1/sqrt(2) onto
    # parallel X-B and perpendicular X-A transitions).
    theta_align: float = float(np.pi / 4.0)

    # Transition dipole moments (C*m), Table S1
    P_A: float = 2.21e-30   # X^2 Sigma_g^+ <-> A^2 Pi_u
    P_B: float = 6.41e-30   # X^2 Sigma_g^+ <-> B^2 Sigma_u^+

    # Ionization potential (eV), Table S1: 15.58 eV
    I_p_eV: float = 15.58

    # Medium particle density (m^-3), Table S1: 6.56e15 mm^-3 = 6.56e24 m^-3
    n_density: float = 6.56e24

    # Medium length (m), Table S1: L = 0.01 mm = 1.0e-5 m
    L_medium: float = 1.0e-5

    # Collision & spontaneous decay rates (rad/s) from Table S1:
    # Gamma   = 0.042 rad/ps      = 4.2e10 rad/s (collisional dephasing)
    # Gamma_a = 1.257e-4 rad/ps   = 1.257e8 rad/s (A^2 Pi_u decay)
    # Gamma_b = 6.39e-7 rad/ps    = 6.39e5 rad/s  (B^2 Sigma_u^+ decay)
    Gamma_coll: float = 4.2e10
    Gamma_a: float = 1.257e8
    Gamma_b: float = 6.39e5

    # Laser timing (s), Table S1 & Eqs. (S26)-(S27):
    # E_p(t) = E_p1 * exp(-((t - tau_p)/(sqrt(2)*tau_pulse))^2)
    tau_p: float = 113.0e-15
    tau_s: float = 213.0e-15      # Table S1: tau_s1 = 213 fs (tau_sp = 100 fs)
    tau_pulse: float = 20.0e-15   # Table S1: tau = 20 fs

    # Wavelengths (m), Table S1
    lambda_p: float = 800.0e-9
    lambda_s: float = 400.0e-9
    lambda_21: float = 1109.0e-9
    lambda_31: float = 919.0e-9
    lambda_41: float = 786.5e-9
    lambda_51: float = 391.0e-9

    # Angular frequencies (rad/s), Table S1
    omega_p: float = 2.36e15
    omega_s: float = 4.71e15
    omega_2: float = 1.70e15
    v_1: float = 3.51e14
    v_2: float = 6.97e14
    omega_3: float = 4.82e15

    # Detunings (rad/s), Table S1
    Delta_2: float = 6.67e14
    Delta_3: float = 3.05e14
    Delta_4: float = -4.04e13
    Delta_5p: float = -2.46e15
    Delta_5s: float = -1.08e14

    # Tunneling ionization rate prefactor W_0 (Hz), Table S1: 3.13431e20 Hz
    # Calibrated so integral_(-inf)^(+inf) W(t) dt gives ~10% ionization (rho_00 -> 0.90)
    W_0: float = 3.13431e20

    # Exact ab-initio DVR Franck-Condon branching ratios F_ii (Supplement 1, Eq. S30):
    #   F_00 = -1 (neutral N2 X^1 Sigma_g^+)
    #   F_11 = 0.55825 (X^2 Sigma_g^+, v=0)   [electronic weight 3/5 * FC]
    #   F_22 = 0.05305 (A^2 Pi_u, v=0)        [electronic weight 1/5 * FC]
    #   F_33 = 0.06259 (A^2 Pi_u, v=1)        [electronic weight 1/5 * FC]
    #   F_44 = 0.05202 (A^2 Pi_u, v=2)        [electronic weight 1/5 * FC]
    #   F_55 = 0.17885 (B^2 Sigma_u^+, v=0)   [electronic weight 1/5 * FC]
    # Note: sum_{i=1}^5 F_ii = 0.90476; remaining F_other = 0.09524 populates
    # higher vibrational spectator levels outside the 5-level ionic subspace.
    branching_ratios: np.ndarray = field(
        default_factory=lambda: np.array(
            [0.55825, 0.05305, 0.06259, 0.05202, 0.17885], dtype=float
        )
    )

    # Mode volume V (m^3) linking electric field peak amplitude to photon amplitude alpha:
    # For quantized traveling field E_hat = E_0 * (a exp(-iwt) + a^dag exp(iwt)) with
    # E_0 = sqrt(hbar * omega_s / (2 * eps0 * V)), the classical envelope satisfies
    # E_peak = 2 * E_0 * |alpha| = sqrt(2 * hbar * omega_s / (eps0 * V)) * |alpha|,
    # ensuring exact electromagnetic energy match 0.5 * eps0 * E_peak^2 * V = hbar * omega_s * |alpha|^2.
    # Calibrated so I_seed = 2.2e12 W/m^2 (E_peak = 4.071e7 V/m) -> |alpha_0| = 2439.48.
    mode_volume: float = 4.028e-16

    @property
    def I_p_J(self) -> float:
        return self.I_p_eV * E_CHARGE

    @property
    def E_pump_peak_lab(self) -> float:
        """Lab-frame peak electric field sqrt(2 * I_pump / (c * eps0)) (V/m)."""
        return float(np.sqrt(2.0 * self.I_pump / (C_LIGHT * EPS0)))

    @property
    def E_pump_eff(self) -> float:
        """
        Effective projected pump field E_p1 = cos(theta_align) * E_pump_peak_lab
        (= sqrt(I_pump / (c * eps0)) = 2.418e10 V/m for theta = pi/4), matching
        the 10% tunneling ionization condition and Fig. 2(a)-(b) of Li et al. (2020).
        """
        return float(np.cos(self.theta_align) * self.E_pump_peak_lab)

    @property
    def E_seed_peak(self) -> float:
        """Lab-frame peak electric field amplitude of seed pulse (V/m)."""
        return float(np.sqrt(2.0 * self.I_seed / (C_LIGHT * EPS0)))

    @property
    def E_crit_tunnel(self) -> float:
        """Critical field 2*(2*I_p)^(3/2)*sqrt(m_e)/(3*e*hbar) in ADK exponent (V/m)."""
        return float(
            2.0 * (2.0 * self.I_p_J) ** 1.5 * np.sqrt(M_ELECTRON)
            / (3.0 * E_CHARGE * HBAR)
        )

    @property
    def E_vac_seed(self) -> float:
        """Single-photon vacuum field amplitude sqrt(hbar*omega_s / (2*eps0*V)) (V/m)."""
        return float(np.sqrt(HBAR * self.omega_s / (2.0 * EPS0 * self.mode_volume)))

    @property
    def alpha_seed_nominal(self) -> float:
        """Nominal coherent amplitude |alpha_0| = E_seed_peak / (2 * E_vac_seed)."""
        return self.E_seed_peak / (2.0 * self.E_vac_seed)

    @property
    def gamma_perp_391(self) -> float:
        """
        Transverse coherence decay rate of the B^2 Sigma_u^+ <-> X^2 Sigma_g^+
        (391 nm) lasing transition from Eq. (S14): gamma_perp = Gamma_coll + Gamma_b / 2.
        """
        return float(self.Gamma_coll + 0.5 * self.Gamma_b)

    def stimulated_cross_section(self, detuning_391: float = 0.0) -> float:
        """
        Effective stimulated emission/absorption cross section sigma_eff (m^2)
        for the 391-nm air-laser mode at detuning Delta = omega - omega_{51},
        including the theta = pi/4 dipole projection cos^2(theta_align) = 1/2:
            sigma_eff(Delta) = (2*pi * P_{B,eff}^2 / (hbar*eps0*lambda_51))
                               * gamma_perp / (gamma_perp^2 + Delta^2)
        """
        P_B_eff = self.P_B * np.cos(self.theta_align)
        g_perp = self.gamma_perp_391
        prefactor = 2.0 * np.pi * (P_B_eff ** 2) / (HBAR * EPS0 * self.lambda_51)
        return float(prefactor * g_perp / (g_perp ** 2 + detuning_391 ** 2))
