"""
Generate clean, compact, 300-DPI publication-ready figures directly in the
workspace root for the revised NJP manuscript (NJP-120597):
  - Fig2_medium.png
  - Fig3_squeezed.png
  - Fig4_cat_wigner.png
  - Fig5_validation_sat.png

Physical figure widths (7.8–8.6 in) are matched closely to the 6.69 in (170 mm)
NJP text width so that 9–10 pt typography renders crisply at ~7.5–8.5 pt in print.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import fp_model  # noqa: F401  (sets Windows conda DLL paths before numpy/scipy)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D

from fp_model.params import N2PlusParams
from fp_model.medium_mbe import solve_n2plus_medium
from fp_model.fokker_planck import (
    ChannelParams,
    uniform_channel,
    matched_gain_ideal_pia,
    gaussian_squeezed_moments,
    evaluate_gaussian_s_dist,
    evaluate_cat_s_dist,
    solve_fokker_planck_2d_pde,
    fock_coherent_ket,
    fock_squeezed_coherent_ket,
    fock_cat_ket,
    solve_fock_gksl_master_eq,
)
from fp_model.observables import (
    observables_squeezed_state,
    observables_cat_state,
    observables_from_fock_rho,
    husimi_q_phase_dist_gaussian,
    wigner_negativity_volume,
)

# True-to-scale publication rcParams (matched to 6.69 in printed text width)
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 9.2,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.2,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "axes.linewidth": 0.85,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "grid.alpha": 0.22,
    "grid.linewidth": 0.6,
})


def _fock_wigner_slice_x(rho: np.ndarray, x_vals: np.ndarray, p_val: float) -> np.ndarray:
    """Evaluate exact Wigner slice W(x, p_val) from Fock density matrix rho."""
    from scipy.linalg import expm

    n_dim = rho.shape[0]
    a = np.zeros((n_dim, n_dim), dtype=complex)
    for n in range(1, n_dim):
        a[n - 1, n] = np.sqrt(float(n))
    ad = a.conj().T
    parity = np.diag([(-1.0) ** n for n in range(n_dim)])

    vals = np.empty(len(x_vals), dtype=float)
    for idx, xv in enumerate(x_vals):
        al = complex(xv, p_val)
        D = expm(al * ad - np.conj(al) * a)
        vals[idx] = (2.0 / np.pi) * np.real(np.trace((D.conj().T @ rho @ D) @ parity))
    return vals


def make_fig2_medium(params: N2PlusParams) -> float:
    """Fig. 2: Compact 2x2 Stage 1 N2 / N2+ medium dynamics & PPRM control of n_sp."""
    med_full = solve_n2plus_medium(params, include_A_states=True)
    med_noA = solve_n2plus_medium(params, include_A_states=False)

    pump_scales = np.linspace(0.85, 1.20, 15)
    I_rel = pump_scales ** 2
    inv_f, inv_n, nsp_f = [], [], []
    for ps in pump_scales:
        mf = solve_n2plus_medium(params, include_A_states=True, pump_scale=float(ps), n_points=261)
        mn = solve_n2plus_medium(params, include_A_states=False, pump_scale=float(ps), n_points=261)
        inv_f.append(mf.inversion)
        inv_n.append(mn.inversion)
        nsp_f.append(mf.n_sp)

    fig, axes = plt.subplots(2, 2, figsize=(7.8, 4.9), constrained_layout=True)
    t_fs = med_full.t * 1e15
    tau_s_fs = med_full.t_eval * 1e15
    tau_p_fs = params.tau_p * 1e15
    tau_w_fs = params.tau_pulse * 1e15

    # (a) Five-level ionic populations
    ax = axes[0, 0]
    pump_env = np.exp(-((t_fs - tau_p_fs) / tau_w_fs) ** 2)
    ax.fill_between(t_fs, 0.0, 0.0235 * pump_env, color="0.82", alpha=0.35, label="Pump intensity")
    ax.plot(t_fs, np.real(med_full.rho_ion[:, 0, 0]), "#2ca02c", ls="--", lw=1.8, label=r"$X(v=0)\;\rho_{11}$")
    ax.plot(t_fs, np.real(med_full.rho_ion[:, 1, 1]), "#9467bd", ls=":", lw=1.6, label=r"$A(v=0)\;\rho_{22}$")
    ax.plot(t_fs, np.real(med_full.rho_ion[:, 2, 2]), "#ff7f0e", ls="-.", lw=1.6, label=r"$A(v=1)\;\rho_{33}$")
    ax.plot(t_fs, np.real(med_full.rho_ion[:, 3, 3]), "#1f77b4", ls="-", lw=1.7, label=r"$A(v=2)\;\rho_{44}$")
    ax.plot(t_fs, np.real(med_full.rho_ion[:, 4, 4]), "#d62728", ls="-", lw=2.0, label=r"$B(v=0)\;\rho_{55}$")
    ax.axvline(tau_s_fs, color="0.35", ls=":", lw=1.1)
    ax.text(tau_s_fs + 3.0, 0.0020, r"$\tau_s$", fontsize=8.5, color="0.25")
    ax.set_xlim(0, 260)
    ax.set_ylim(-0.0005, 0.0248)
    ax.set_xlabel("Time (fs)")
    ax.set_ylabel("Ionic population")
    ax.set_title(r"(a) Six-level $\mathrm{N}_2^+$ dynamics (ADK + PPRM)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=1,
              handlelength=1.8, labelspacing=0.25, borderpad=0.35, fontsize=7.2)
    ax.grid(True)

    # (b) Inversion ablation
    ax = axes[0, 1]
    w_full = np.real(med_full.rho_ion[:, 4, 4] - med_full.rho_ion[:, 0, 0])
    w_noA = np.real(med_noA.rho_ion[:, 4, 4] - med_noA.rho_ion[:, 0, 0])
    ax.axhspan(0.0, 0.0095, color="#2ca02c", alpha=0.08)
    ax.plot(t_fs, w_full, "#d62728", lw=2.0, label=r"Full model ($X$–$A$–$B$ PPRM)")
    ax.plot(t_fs, w_noA, "#1f77b4", ls="--", lw=1.8, label=r"No $A^2\Pi_u$ coupling ($P_A=0$)")
    ax.axhline(0.0, color="k", lw=0.75, alpha=0.55)
    ax.axvline(tau_s_fs, color="0.35", ls=":", lw=1.1)
    ax.text(207, 0.0056, r"$w=+0.00431$ (gain)", fontsize=7.5, color="#b2182b", fontweight="bold", ha="right")
    ax.text(207, -0.0298, r"$w=-0.03283$ (loss)", fontsize=7.5, color="#1f77b4", ha="right")
    ax.set_xlim(0, 260)
    ax.set_ylim(-0.0365, 0.0095)
    ax.set_xlabel("Time (fs)")
    ax.set_ylabel(r"Inversion $w = \rho_{55}-\rho_{11}$")
    ax.set_title(r"(b) Role of $A^2\Pi_u$ reservoir in inversion")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.36), frameon=True, framealpha=0.92,
              handlelength=1.9, fontsize=7.4)
    ax.grid(True)

    # (c) Inversion vs pump intensity
    ax = axes[1, 0]
    ax.axhspan(0.0, 0.065, color="#2ca02c", alpha=0.08)
    ax.plot(I_rel, inv_f, color="#d62728", marker="o", ms=4.0, lw=1.8, label=r"Full model ($X$–$A$–$B$)")
    ax.plot(I_rel, inv_n, color="#1f77b4", marker="s", ms=3.8, ls="--", lw=1.7, label=r"No $A^2\Pi_u$ ($P_A=0$)")
    ax.axhline(0.0, color="k", lw=0.75, alpha=0.55)
    ax.axvline(1.0, color="0.45", ls=":", lw=1.0)
    ax.set_ylim(-0.285, 0.065)
    ax.set_xlabel(r"Relative pump intensity $A_p / A_{p,0}$")
    ax.set_ylabel(r"Prepared inversion $w(\tau_s)$")
    ax.set_title(r"(c) Prepared inversion vs. pump intensity")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.5)
    ax.grid(True)

    # (d) Excess spontaneous-emission noise factor n_sp
    ax = axes[1, 1]
    ax.fill_between(I_rel, 1.0, nsp_f, color="#d62728", alpha=0.10)
    ax.plot(I_rel, nsp_f, color="#d62728", marker="o", ms=4.0, lw=1.9,
            label=r"$\mathrm{N}_2^+$ air laser $n_{\mathrm{sp}}$")
    ax.axhline(1.0, color="k", ls=":", lw=1.4, label=r"Ideal PIA ($n_{\mathrm{sp}}=1$)")
    ax.plot([1.0], [med_full.n_sp], marker="*", color="k", ms=9.5, zorder=5,
            label=rf"Nominal ($n_{{\mathrm{{sp}}}}={med_full.n_sp:.2f}$)")
    ax.text(0.89, 2.15, "Partial-inversion\nexcess noise", fontsize=7.5, color="#9e1c20", ha="center")
    ax.set_xlabel(r"Relative pump intensity $A_p / A_{p,0}$")
    ax.set_ylabel(r"Excess noise factor $n_{\mathrm{sp}}$")
    ax.set_ylim(0.55, 5.85)
    ax.set_title(r"(d) Pump control of excess noise factor $n_{\mathrm{sp}}$")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.43), frameon=True, framealpha=0.92, fontsize=7.4)
    ax.grid(True)

    fig.savefig(ROOT_DIR / "Fig2_medium.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved Fig2_medium.png (n_sp={med_full.n_sp:.3f}, G(L)={med_full.single_pass_gain_L:.2f})")
    return med_full.n_sp


def _draw_cov_ellipse(ax, V, color, ls="-", lw=1.9, label=None, n_std=1.0):
    vals, vecs = np.linalg.eigh(V)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle_deg = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
    width = 2.0 * n_std * np.sqrt(vals[0])
    height = 2.0 * n_std * np.sqrt(vals[1])
    ell = Ellipse((0.0, 0.0), width=width, height=height, angle=angle_deg,
                  facecolor="none", edgecolor=color, linestyle=ls, linewidth=lw, label=label)
    ax.add_patch(ell)


def make_fig3_squeezed(n_sp_air: float, G_nominal: float) -> None:
    """Fig. 3: Compact, uncluttered 2x3 squeezed-state benchmark with shared top legend."""
    a0 = 2439.0
    G_grid = np.concatenate([np.linspace(1.0, 2.4, 70), np.linspace(2.6, 20.0, 60)])

    fig, axes = plt.subplots(2, 3, figsize=(8.8, 5.15), constrained_layout=True)

    # Shared figure-level legend for panels (b)-(d)
    shared_handles = [
        Line2D([0], [0], color="#1f77b4", lw=2.0, label=r"Coherent ($r=0$)"),
        Line2D([0], [0], color="#ff7f0e", lw=2.0, label=r"Squeezed ($r=0.5$)"),
        Line2D([0], [0], color="#d62728", lw=2.0, label=r"Squeezed ($r=1.0$)"),
        Line2D([0], [0], color="0.25", lw=2.0, ls="-", label=rf"Solid: $\mathrm{{N}}_2^+$ air ($n_{{\mathrm{{sp}}}}={n_sp_air:.2f}$)"),
        Line2D([0], [0], color="0.25", lw=1.6, ls="--", label=r"Dashed: ideal PIA ($n_{\mathrm{sp}}=1$)"),
    ]
    fig.legend(
        handles=shared_handles,
        loc="outside upper center",
        ncol=5,
        frameon=True,
        framealpha=0.95,
        columnspacing=1.0,
        handlelength=1.8,
        handletextpad=0.45,
        fontsize=7.6,
        borderpad=0.35,
    )

    # (a) Centered 1-sigma Wigner covariance ellipses at G=1.5, phi_rot=-0.25 rad (r=1.0)
    ax = axes[0, 0]
    ch_id = ChannelParams(G=1.0, N_add=0.0)
    ch_air_e = ChannelParams(G=1.5, N_add=n_sp_air * 0.5, phi_rot=-0.25)
    ch_pia_e = matched_gain_ideal_pia(ch_air_e)
    _, V_in = gaussian_squeezed_moments(a0, 1.0, ch_id)
    _, V_pia = gaussian_squeezed_moments(a0, 1.0, ch_pia_e)
    _, V_air = gaussian_squeezed_moments(a0, 1.0, ch_air_e)
    _draw_cov_ellipse(ax, 0.25 * np.eye(2), "0.45", ls=":", lw=1.3, label="SQL")
    _draw_cov_ellipse(ax, V_in, "#1f77b4", ls="-", lw=1.8, label=r"Input ($r=1.0$)")
    _draw_cov_ellipse(ax, V_pia, "#2ca02c", ls="--", lw=1.8, label=r"PIA ($G=1.5$)")
    _draw_cov_ellipse(ax, V_air, "#d62728", ls="-", lw=2.0, label=r"$\mathrm{N}_2^+$ ($G=1.5$)")
    ax.set_xlim(-2.35, 3.05)
    ax.set_ylim(-2.20, 3.55)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\Delta x = \mathrm{Re}(\alpha-\bar{\alpha})$")
    ax.set_ylabel(r"$\Delta p = \mathrm{Im}(\alpha-\bar{\alpha})$")
    ax.set_title(r"(a) Wigner $1\sigma$ ellipses ($\phi_{\mathrm{rot}}=-0.25\,\mathrm{rad}$)")
    ax.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.94,
              handlelength=1.6, labelspacing=0.2, borderpad=0.28)
    ax.grid(True)

    # Compute curves across G_grid
    r_specs = [
        (0.0, "#1f77b4"),
        (0.5, "#ff7f0e"),
        (1.0, "#d62728"),
    ]
    for r_val, col in r_specs:
        qm_a, qm_p = [], []
        sq_a, sq_p = [], []
        pu_a, pu_p = [], []
        rn_a, dp_a, rn_p, dp_p = [], [], [], []
        for G in G_grid:
            ca = ChannelParams(G=float(G), N_add=n_sp_air * (float(G) - 1.0))
            cp = matched_gain_ideal_pia(ca)
            oa = observables_squeezed_state(a0, r_val, ca)
            op = observables_squeezed_state(a0, r_val, cp)
            qm_a.append(oa.Q_M); qm_p.append(op.Q_M)
            sq_a.append(oa.squeezing_dB); sq_p.append(op.squeezing_dB)
            pu_a.append(oa.purity); pu_p.append(op.purity)
            rn_a.append(np.sqrt(oa.var_n) / oa.mean_n); dp_a.append(oa.delta_phi_H)
            rn_p.append(np.sqrt(op.var_n) / op.mean_n); dp_p.append(op.delta_phi_H)

        # (b) Mandel Q_M
        axes[0, 1].plot(G_grid, qm_a, color=col, lw=1.9)
        axes[0, 1].plot(G_grid, qm_p, color=col, ls="--", lw=1.4, alpha=0.88)

        # (c) Squeezing dB
        mz = G_grid <= 2.4
        axes[0, 2].plot(G_grid[mz], np.array(sq_a)[mz], color=col, lw=1.9)
        axes[0, 2].plot(G_grid[mz], np.array(sq_p)[mz], color=col, ls="--", lw=1.4, alpha=0.88)

        # (d) Purity
        axes[1, 0].semilogy(G_grid, pu_a, color=col, lw=1.9)
        axes[1, 0].semilogy(G_grid, pu_p, color=col, ls="--", lw=1.4, alpha=0.88)

        # (e) Operational phase vs relative photon-number uncertainty (r=0)
        if r_val == 0.0:
            axes[1, 1].plot(G_grid, np.array(rn_a) * 1e4, color="#d62728", lw=1.9,
                            label=r"$\Delta\hat{n}/\langle\hat{n}\rangle$ ($\mathrm{N}_2^+$)")
            axes[1, 1].plot(G_grid, np.array(dp_a) * 1e4, color="#1f77b4", lw=1.9,
                            label=r"$\Delta\phi_H$ ($\mathrm{N}_2^+$)")
            axes[1, 1].plot(G_grid, np.array(rn_p) * 1e4, color="#d62728", ls="--", lw=1.45,
                            label=r"$\Delta\hat{n}/\langle\hat{n}\rangle$ (PIA)")
            axes[1, 1].plot(G_grid, np.array(dp_p) * 1e4, color="#1f77b4", ls="--", lw=1.45,
                            label=r"$\Delta\phi_H$ (PIA, const.)")

    # Format (b) Mandel Q_M
    ax = axes[0, 1]
    ax.axvline(G_nominal, color="0.45", ls=":", lw=1.15)
    ax.axhline(0.0, color="k", lw=0.7, alpha=0.5)
    ax.text(G_nominal + 0.4, 166, rf"$G(L)={G_nominal:.1f}$", fontsize=7.4, color="0.3")
    ax.text(6.6, 108, r"$\mathrm{N}_2^+$ air", fontsize=7.8, color="#b2182b", fontweight="bold", ha="center")
    ax.text(14.5, 42, "Ideal PIA", fontsize=7.8, color="0.3", ha="center")
    ax.set_xlim(1.0, 20.0)
    ax.set_xlabel("Intensity gain $G$")
    ax.set_ylabel(r"Mandel parameter $Q_M$")
    ax.set_title(r"(b) Photon statistics $Q_M(G)$")
    ax.grid(True)

    # Format (c) Squeezing dB
    ax = axes[0, 2]
    g_c_air = 1.0 + 1.0 / (2.0 * n_sp_air - 1.0)
    ax.axhspan(0.0, 9.5, color="#2ca02c", alpha=0.08)
    ax.axhline(0.0, color="k", ls=":", lw=1.0)
    ax.axvline(2.0, color="0.35", ls="--", lw=1.1)
    ax.axvline(g_c_air, color="#d62728", ls=":", lw=1.25)
    ax.text(1.54, 6.7, "Sub-SQL\nsqueezing", fontsize=7.2, color="#1b7837", ha="center")
    ax.text(g_c_air + 0.03, -11.9, rf"$G_c={g_c_air:.2f}$", fontsize=7.3, color="#b2182b", rotation=90, va="bottom")
    ax.text(2.03, 2.1, r"Caves $G=2$", fontsize=7.3, color="0.25", rotation=90, va="bottom")
    ax.set_xlim(1.0, 2.4)
    ax.set_ylim(-12.5, 9.5)
    ax.set_xlabel("Intensity gain $G$")
    ax.set_ylabel("Quadrature squeezing (dB)")
    ax.set_title(r"(c) Squeezing vs. Caves 3-dB limit")
    ax.grid(True)

    # Format (d) Purity
    ax = axes[1, 0]
    ax.axvline(G_nominal, color="0.45", ls=":", lw=1.15)
    ax.text(G_nominal + 0.4, 0.45, rf"$G(L)={G_nominal:.1f}$", fontsize=7.4, color="0.3")
    ax.text(12.2, 0.055, "Ideal PIA", fontsize=7.8, color="0.3")
    ax.text(3.2, 0.011, r"$\mathrm{N}_2^+$ air", fontsize=7.8, color="#b2182b", fontweight="bold")
    ax.set_xlim(1.0, 20.0)
    ax.set_xlabel("Intensity gain $G$")
    ax.set_ylabel(r"State purity $\mathcal{P}=\mathrm{Tr}(\hat{\rho}_F^2)$")
    ax.set_title(r"(d) Purity collapse $\mathcal{P}(G)$")
    ax.grid(True, which="both")

    # Format (e) Relative uncertainty vs phase uncertainty
    ax = axes[1, 1]
    ax.axvline(G_nominal, color="0.45", ls=":", lw=1.05)
    ax.set_xlim(1.0, 20.0)
    ax.set_ylim(2.1, 13.6)
    ax.set_xlabel("Intensity gain $G$")
    ax.set_ylabel(r"Uncertainty ($\times 10^{-4}$)")
    ax.set_title(r"(e) $\Delta\hat{n}/\langle\hat{n}\rangle$ vs. $\Delta\phi_H$ ($r=0$)")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), fontsize=7.0,
              frameon=True, framealpha=0.92, handlelength=1.7, labelspacing=0.22, borderpad=0.3)
    ax.grid(True)

    # Format (f) Heterodyne phase distribution P_Q(phi - phi_0) at G(L)=10.8 (r=0)
    ax = axes[1, 2]
    ch_air_L = ChannelParams(G=G_nominal, N_add=n_sp_air * (G_nominal - 1.0))
    ch_pia_L = matched_gain_ideal_pia(ch_air_L)
    m_in, V_in0 = gaussian_squeezed_moments(a0, 0.0, ch_id)
    m_pia, V_pia0 = gaussian_squeezed_moments(a0, 0.0, ch_pia_L)
    m_air, V_air0 = gaussian_squeezed_moments(a0, 0.0, ch_air_L)
    phi_in, pq_in = husimi_q_phase_dist_gaussian(m_in, V_in0)
    phi_pia, pq_pia = husimi_q_phase_dist_gaussian(m_pia, V_pia0)
    phi_air, pq_air = husimi_q_phase_dist_gaussian(m_air, V_air0)

    ax.plot(phi_in * 1e3, pq_in * 1e-3, color="k", lw=2.2, label="Input ($G=1.0$)")
    ax.plot(phi_pia * 1e3, pq_pia * 1e-3, color="#2ca02c", ls="--", lw=1.8, label="Ideal PIA (inv.)")
    ax.plot(phi_air * 1e3, pq_air * 1e-3, color="#d62728", lw=2.0, label=r"$\mathrm{N}_2^+$ air ($2.10\times$)")
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(0.0, 1.72)
    ax.set_xlabel(r"Phase offset $\phi-\phi_0$ (mrad)")
    ax.set_ylabel(r"$P_Q(\phi)$ ($\mathrm{mrad}^{-1}$)")
    ax.set_title(rf"(f) Heterodyne phase at $G(L)={G_nominal:.1f}$")
    ax.legend(loc="upper right", fontsize=7.1, frameon=True, framealpha=0.92,
              handlelength=1.6, labelspacing=0.22, borderpad=0.3)
    ax.grid(True)

    fig.savefig(ROOT_DIR / "Fig3_squeezed.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved Fig3_squeezed.png")


def make_fig4_cat_wigner(n_sp_air: float) -> None:
    """Fig. 4: Compact 2x3 cat-state Wigner fringes (zoomed), decoherence, P(n), P_PB(phi)."""
    fig, axes = plt.subplots(2, 3, figsize=(8.8, 5.05), constrained_layout=True)

    # Compute N_W on fine full domain [-6, 6]^2 for converged integration, plot zoomed window
    xg = np.linspace(-6.0, 6.0, 521)
    dx = xg[1] - xg[0]
    X, P = np.meshgrid(xg, xg, indexing="ij")
    gamma = 2.0

    ch_in = ChannelParams(G=1.0, N_add=0.0)
    ch_pia = ChannelParams(G=1.08, N_add=0.08, phi_rot=-0.20)
    ch_air = ChannelParams(G=1.08, N_add=n_sp_air * 0.08, phi_rot=-0.20)

    for col_idx, (ax, ch, title) in enumerate([
        (axes[0, 0], ch_in, r"(a) Input cat ($G=1.00$)"),
        (axes[0, 1], ch_pia, r"(b) Ideal PIA ($G=1.08$)"),
        (axes[0, 2], ch_air, r"(c) $\mathrm{N}_2^+$ air ($G=1.08$)"),
    ]):
        W = evaluate_cat_s_dist(X, P, gamma, ch, s=0.0)
        vmax = float(np.max(np.abs(W)))
        im = ax.pcolormesh(xg, xg, W.T, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        neg = wigner_negativity_volume(W, dx, dx)
        ax.set_xlim(-4.2, 4.2)
        ax.set_ylim(-3.2, 3.2)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel(r"$x = \mathrm{Re}\,\alpha$")
        if col_idx == 0:
            ax.set_ylabel(r"$p = \mathrm{Im}\,\alpha$")
        else:
            ax.set_yticklabels([])
        ax.text(
            0.04, 0.93, rf"$N_W={neg:.3f}$",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="0.75", alpha=0.90),
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
        tick_v = np.floor(vmax * 100.0) / 100.0
        cbar.set_ticks([-tick_v, 0.0, tick_v])
        cbar.ax.tick_params(labelsize=7.5, length=2.0)
        if col_idx == 2:
            cbar.set_label(r"$W(x,p)$", fontsize=8.0, labelpad=2.0)

    # (d) Decoherence curves vs G
    G_s = np.linspace(1.0, 2.0, 51)
    neg_a, neg_p, vis_a, vis_p = [], [], [], []
    for G in G_s:
        ca = ChannelParams(G=float(G), N_add=n_sp_air * (float(G) - 1.0))
        cp = matched_gain_ideal_pia(ca)
        vis_a.append(observables_cat_state(gamma, ca).fringe_visibility)
        vis_p.append(observables_cat_state(gamma, cp).fringe_visibility)
        neg_a.append(wigner_negativity_volume(evaluate_cat_s_dist(X, P, gamma, ca, s=0.0), dx, dx))
        neg_p.append(wigner_negativity_volume(evaluate_cat_s_dist(X, P, gamma, cp, s=0.0), dx, dx))

    ax = axes[1, 0]
    ax.plot(G_s, neg_a, "#d62728", lw=2.0, label=r"$N_W$ ($\mathrm{N}_2^+$ air)")
    ax.plot(G_s, neg_p, "#1f77b4", ls="--", lw=1.8, label=r"$N_W$ (Ideal PIA)")
    ax.plot(G_s, vis_a, "#d62728", ls=":", lw=1.6, label=r"$\mathcal{V}_{\mathrm{fringe}}$ ($\mathrm{N}_2^+$)")
    ax.plot(G_s, vis_p, "#1f77b4", ls=":", lw=1.6, label=r"$\mathcal{V}_{\mathrm{fringe}}$ (PIA)")
    ax.set_xlim(1.0, 2.0)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("Intensity gain $G$")
    ax.set_ylabel(r"$N_W$ / visibility $\mathcal{V}_{\mathrm{fringe}}$")
    ax.set_title(r"(d) Cat-state decoherence ($\gamma=2$)")
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.92,
              handlelength=1.7, labelspacing=0.22, borderpad=0.3)
    ax.grid(True)

    # Exact Fock GKSL evolution at G=1.40, phi_rot=-0.25 rad
    G_fk = 1.40
    aA_fk = n_sp_air * np.log(G_fk)
    aB_fk = (n_sp_air - 1.0) * np.log(G_fk)
    n_fock = 100
    ket_in = fock_cat_ket(gamma, n_fock)
    rho_in = np.outer(ket_in, ket_in.conj())
    rho_out, _, _ = solve_fock_gksl_master_eq(rho_in, z_max=1.0, alpha_A=aA_fk, alpha_B=aB_fk, beta_disp=-0.25)
    obs_in = observables_from_fock_rho(rho_in)
    obs_out = observables_from_fock_rho(rho_out)

    # (e) Exact photon-number distribution P(n)
    ax = axes[1, 1]
    n_idx = np.arange(26)
    ax.bar(n_idx - 0.19, obs_in["P_n"][:26], width=0.38, color="#1f77b4", alpha=0.85,
           label="Input (even $n$ only)")
    ax.bar(n_idx + 0.19, obs_out["P_n"][:26], width=0.38, color="#d62728", alpha=0.85,
           label=rf"$\mathrm{{N}}_2^+$ ($G={G_fk:.2f}$)")
    ax.set_xlim(-0.8, 25.5)
    ax.set_xlabel("Photon number $n$")
    ax.set_ylabel("Probability $P(n)$")
    ax.set_title("(e) Parity washout (Fock GKSL)")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92,
              handlelength=1.4, labelspacing=0.25, borderpad=0.3)
    ax.grid(True)

    # (f) Exact Pegg-Barnett phase distribution P_PB(phi)
    ax = axes[1, 2]
    ax.plot(obs_in["phi_grid"], obs_in["P_PB"], "#1f77b4", ls="--", lw=1.7, label="Input cat")
    ax.plot(obs_out["phi_grid"], obs_out["P_PB"], "#d62728", lw=1.9,
            label=rf"$\mathrm{{N}}_2^+$ ($G={G_fk:.2f}, \phi_{{\mathrm{{rot}}}}=-0.25\,\mathrm{{rad}}$)")
    ax.set_xlim(-np.pi, np.pi)
    ax.set_xticks([-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi])
    ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
    ax.set_ylim(-0.02, 0.99)
    ax.set_xlabel(r"Optical phase $\phi$ (rad)")
    ax.set_ylabel(r"$P_{\mathrm{PB}}(\phi)$ ($\mathrm{rad}^{-1}$)")
    ax.set_title(r"(f) Pegg–Barnett phase $P_{\mathrm{PB}}(\phi)$")
    ax.legend(loc="upper center", fontsize=7.1, frameon=True, framealpha=0.92,
              handlelength=1.6, labelspacing=0.22, borderpad=0.28)
    ax.grid(True)

    fig.savefig(ROOT_DIR / "Fig4_cat_wigner.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved Fig4_cat_wigner.png")


def make_fig5_validation_sat(n_sp_air: float) -> None:
    """Fig. 5: Compact 1x3 three-way validation, purity theorem, & Carmichael saturation."""
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.85), constrained_layout=True)
    ch_id = ChannelParams(G=1.0, N_add=0.0)

    # (a) 3-way validation: Analytical FP vs 2D PDE FP vs Fock GKSL Wigner slice
    G_t = 1.40
    aA_t = n_sp_air * np.log(G_t)
    aB_t = (n_sp_air - 1.0) * np.log(G_t)
    beta_t = -0.25
    ch_t = uniform_channel(aA_t, aB_t, length=1.0, beta_disp=beta_t)

    x_pde = np.linspace(-10.0, 10.0, 192, endpoint=False)
    dx_p = x_pde[1] - x_pde[0]
    Xp, Pp = np.meshgrid(x_pde, x_pde, indexing="ij")
    m0, V0 = gaussian_squeezed_moments(2.0, 0.6, ch_id)
    W0 = evaluate_gaussian_s_dist(Xp, Pp, m0, V0, s=0.0)
    W_pde, _ = solve_fokker_planck_2d_pde(
        W0, x_pde, x_pde, z_max=1.0, alpha_A=aA_t, alpha_B=aB_t, beta_disp=beta_t, s=0.0, n_steps=200
    )
    m_out, V_out = gaussian_squeezed_moments(2.0, 0.6, ch_t)
    W_an = evaluate_gaussian_s_dist(Xp, Pp, m_out, V_out, s=0.0)
    l2_err = float(np.sqrt(np.sum((W_pde - W_an) ** 2) * dx_p * dx_p))

    j_mid = int(np.argmax(np.max(W_an, axis=0)))
    p_mid = float(x_pde[j_mid])

    n_fock = 100
    ket_sq = fock_squeezed_coherent_ket(2.0, 0.6, n_fock)
    rho_sq, _, _ = solve_fock_gksl_master_eq(
        np.outer(ket_sq, ket_sq.conj()), z_max=1.0, alpha_A=aA_t, alpha_B=aB_t, beta_disp=beta_t
    )
    x_fock_pts = np.linspace(-4.0, 8.0, 17)
    W_fock_pts = _fock_wigner_slice_x(rho_sq, x_fock_pts, p_mid)

    ax = axes[0]
    ax.plot(x_pde, W_an[:, j_mid], "k-", lw=2.0, label="Analytical FP")
    ax.plot(x_pde[::6], W_pde[::6, j_mid], "o", color="#d62728", ms=3.8,
            label=rf"2D PDE ($L_2={l2_err:.2e}$)".replace("e-12", r"\times 10^{-12}"))
    ax.plot(x_fock_pts, W_fock_pts, "^", color="#1f77b4", ms=4.5, mfc="none", mew=1.2,
            label="Fock GKSL")
    ax.set_xlim(-4.5, 8.8)
    ax.set_ylim(-0.004, 0.148)
    ax.set_xlabel(r"$x = \mathrm{Re}\,\alpha$")
    ax.set_ylabel(r"$W(x, p_{\max})$")
    ax.set_title("(a) Three-way solver validation")
    ax.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.92,
              handlelength=1.4, labelspacing=0.22, borderpad=0.28)
    ax.grid(True)

    # (b) Exact purity-loss regimes at matched net gain g0 = 0.50 (Analytical vs Fock GKSL)
    ax = axes[1]
    z_pts = np.linspace(0.0, 0.8, 9)
    ket_c = fock_coherent_ket(2.0, 80)
    rho_c0 = np.outer(ket_c, ket_c.conj())
    g0_ref = 0.50
    regimes = [
        (0.0, g0_ref, "#2ca02c", "-", r"Pure loss ($\alpha_A=0$)"),
        (g0_ref, 0.0, "#1f77b4", "--", r"Pure inv. ($n_{\mathrm{sp}}=1$)"),
        (n_sp_air * g0_ref, (n_sp_air - 1.0) * g0_ref, "#d62728", "-",
         rf"Partial inv. ($n_{{\mathrm{{sp}}}}={n_sp_air:.2f}$)"),
    ]
    z_dense = np.linspace(0.0, 0.8, 120)
    for aA_r, aB_r, col, ls, lbl in regimes:
        p_an = [1.0 / (1.0 + 2.0 * uniform_channel(aA_r, aB_r, z).N_add) for z in z_dense]
        ax.plot(z_dense, p_an, color=col, ls=ls, lw=1.9, label=lbl)
        p_fk = []
        for z in z_pts[::2]:
            if z == 0.0:
                p_fk.append(1.0)
            else:
                rf, _, _ = solve_fock_gksl_master_eq(rho_c0, z, aA_r, aB_r)
                p_fk.append(float(np.real(np.trace(rf @ rf))))
        ax.plot(z_pts[::2], p_fk, "o", color=col, ms=4.0, mfc="white", mew=1.2)

    ax.set_xlim(0.0, 0.8)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Dimensionless coordinate $z$")
    ax.set_ylabel(r"Purity $\mathcal{P}(z)=\mathrm{Tr}(\hat{\rho}_F^2)$")
    ax.set_title(r"(b) Purity theorem ($g_0=0.50$)")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.45), fontsize=6.7, frameon=True, framealpha=0.92,
              handlelength=1.6, labelspacing=0.22, borderpad=0.28)
    ax.grid(True)

    # (c) Linear weak-seed FP vs Carmichael Ch. 7 gain-saturated laser FP
    ax = axes[2]
    x_sat = np.linspace(-12.0, 12.0, 192, endpoint=False)
    dx_s = x_sat[1] - x_sat[0]
    Xs, Ps = np.meshgrid(x_sat, x_sat, indexing="ij")
    m0_s, V0_s = gaussian_squeezed_moments(3.0, 0.0, ch_id)
    W0_s = evaluate_gaussian_s_dist(Xs, Ps, m0_s, V0_s, s=0.0)
    j0 = int(np.argmin(np.abs(Ps[0, :])))
    r2_grid = Xs * Xs + Ps * Ps

    for n_sat_val, col, ls, tag in [
        (None, "#1f77b4", "--", r"$n_s\to\infty$"),
        (100.0, "#ff7f0e", "-.", r"$n_s=100$"),
        (25.0, "#d62728", "-", r"$n_s=25$"),
    ]:
        W_s, _ = solve_fokker_planck_2d_pde(
            W0_s, x_sat, x_sat, z_max=1.0,
            alpha_A=aA_t, alpha_B=aB_t, beta_disp=0.0, s=0.0, n_sat=n_sat_val, n_steps=200
        )
        mn = float(np.sum(r2_grid * W_s) * dx_s * dx_s) - 0.5
        vn = float(np.sum((r2_grid ** 2) * W_s) * dx_s * dx_s) - (mn + 0.5) ** 2 - 0.25
        qm = vn / mn - 1.0
        ax.plot(Xs[:, j0], W_s[:, j0], color=col, ls=ls, lw=1.9, label=rf"{tag} ($Q_M={qm:.2f}$)")

    ax.set_xlim(-1.0, 8.8)
    ax.set_ylim(0.0, 0.245)
    ax.set_xlabel(r"$x = \mathrm{Re}\,\alpha$ ($p=0$)")
    ax.set_ylabel(r"$W(x, 0)$")
    ax.set_title("(c) Linear vs. Carmichael sat. FP")
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.92,
              handlelength=1.6, labelspacing=0.22, borderpad=0.28)
    ax.grid(True)

    fig.savefig(ROOT_DIR / "Fig5_validation_sat.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved Fig5_validation_sat.png (L2={l2_err:.2e})")


def main() -> None:
    params = N2PlusParams()
    med = solve_n2plus_medium(params, include_A_states=True)
    n_sp_air = make_fig2_medium(params)
    make_fig3_squeezed(n_sp_air, med.single_pass_gain_L)
    make_fig4_cat_wigner(n_sp_air)
    make_fig5_validation_sat(n_sp_air)
    print("All 4 manuscript figures generated successfully!")


if __name__ == "__main__":
    main()
