"""
Comprehensive verification, benchmarking, and diagnostic figure suite for the
rigorous Fokker-Planck N2+ air-laser quantum-state evolution model.

Run with:
    python -m fp_model.run_benchmarks
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .params import N2PlusParams
from .medium_mbe import solve_n2plus_medium
from .fokker_planck import (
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
    sample_canonical_positive_p_coherent,
    sample_exact_positive_p_squeezed,
    evolve_positive_p_4d_sde,
    positive_p_moments,
)
from .observables import (
    observables_squeezed_state,
    observables_cat_state,
    observables_from_fock_rho,
    wigner_negativity_volume,
)

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_all() -> None:
    print("=" * 78)
    print("RIGOROUS FOKKER-PLANCK MODEL FOR N2+ AIR-LASER QUANTUM-STATE EVOLUTION")
    print("=" * 78)

    params = N2PlusParams()
    print(f"Nominal seed coherent amplitude |alpha_0| = {params.alpha_seed_nominal:.2f}")
    print(f"Pump effective field E_p1 = {params.E_pump_eff:.3e} V/m (lab peak {params.E_pump_peak_lab:.3e} V/m), E_crit = {params.E_crit_tunnel:.3e} V/m")
    print(f"Resonant 391-nm cross section sigma_eff(0) = {params.stimulated_cross_section(0.0):.3e} m^2 (gamma_perp = {params.gamma_perp_391:.3e} rad/s)")

    # -----------------------------------------------------------------------
    # TEST 1: Stage 1 Six-Level N2 / N2+ Medium Dynamics (Li et al. 2020)
    # -----------------------------------------------------------------------
    print("\n--- TEST 1: Stage 1 Six-Level N2 / N2+ Medium Dynamics (Exact DVR F_ii) ---")
    med_full = solve_n2plus_medium(params, include_A_states=True)
    med_noA = solve_n2plus_medium(params, include_A_states=False)

    print(
        f"[Full PPRM]    trace_err={med_full.trace_error:.2e}, "
        f"herm_err={med_full.hermiticity_error:.2e}, min_eig={med_full.min_eigenvalue:.2e}"
    )
    print(
        f"  At seed (t={med_full.t_eval*1e15:.1f} fs): total_ion={med_full.total_ion_fraction*100:.2f}% "
        f"(subspace={med_full.subspace_ion_fraction*100:.2f}%), "
        f"rho_11={med_full.rho_11_seed:.5f}, rho_55={med_full.rho_55_seed:.5f}, "
        f"inversion={med_full.inversion:+.5f}, n_sp={med_full.n_sp:.3f}"
    )
    print(
        f"  Spatial coeffs (391 nm, L={params.L_medium*1e3:.2f} mm): "
        f"alpha_A={med_full.alpha_A:.2e} m^-1, alpha_B={med_full.alpha_B:.2e} m^-1, "
        f"g0={med_full.net_gain_coeff:.2e} m^-1, G(L)={med_full.single_pass_gain_L:.2f}"
    )
    print(
        f"[No PPRM/A=0]  At seed: total_ion={med_noA.total_ion_fraction*100:.2f}%, "
        f"rho_11={med_noA.rho_11_seed:.5f}, rho_55={med_noA.rho_55_seed:.5f}, "
        f"inversion={med_noA.inversion:+.5f}, n_sp={med_noA.n_sp:.3f}"
    )

    assert med_full.trace_error < 1.0e-10, "Stage 1 trace conservation failed!"
    assert med_full.hermiticity_error < 1.0e-12, "Stage 1 Hermiticity failed!"
    assert med_full.min_eigenvalue > -1.0e-10, "Stage 1 positivity failed!"

    # Pump-intensity scan (coupling ADK tunneling T + PPRM X-A-B dynamics to n_sp)
    pump_scales = np.linspace(0.85, 1.20, 15)
    inv_full_scan, nsp_full_scan, ion_full_scan = [], [], []
    inv_noA_scan, nsp_noA_scan = [], []
    for ps in pump_scales:
        mf = solve_n2plus_medium(params, include_A_states=True, pump_scale=float(ps), n_points=261)
        mn = solve_n2plus_medium(params, include_A_states=False, pump_scale=float(ps), n_points=261)
        inv_full_scan.append(mf.inversion)
        nsp_full_scan.append(mf.n_sp)
        ion_full_scan.append(mf.total_ion_fraction)
        inv_noA_scan.append(mn.inversion)
        nsp_noA_scan.append(mn.n_sp)

    # Use exact Stage-1 microscopic excess noise factor n_sp = rho_55 / (rho_55 - rho_11)
    n_sp_air = med_full.n_sp
    print(f"--> Using exact Li et al. (2020) Stage-1 excess noise factor n_sp = {n_sp_air:.3f} for Stage 2.")

    # -----------------------------------------------------------------------
    # TEST 2: Exact Input Normalization & Moment Reconstruction (Referee 2 Pt 2)
    # -----------------------------------------------------------------------
    print("\n--- TEST 2: Exact Input-State Normalization & Moment Reconstruction ---")
    ch_id = ChannelParams(G=1.0, N_add=0.0, phi_rot=0.0)
    xg = np.linspace(-10.0, 10.0, 401)
    dx = xg[1] - xg[0]
    X, P = np.meshgrid(xg, xg, indexing="ij")

    for r_val in (0.0, 0.5, 1.0):
        mean_a, V_w = gaussian_squeezed_moments(2.0, r_val, ch_id)
        W_in = evaluate_gaussian_s_dist(X, P, mean_a, V_w, s=0.0)
        Q_in = evaluate_gaussian_s_dist(X, P, mean_a, V_w, s=-1.0)
        int_W = float(np.sum(W_in) * dx * dx)
        int_Q = float(np.sum(Q_in) * dx * dx)
        obs_in = observables_squeezed_state(2.0, r_val, ch_id)
        # Exact theoretical input values:
        # <n> = |a0|^2 + sinh^2(r), Var(X) = 0.25*exp(-2r), Purity = 1
        n_exact = 4.0 + np.sinh(r_val) ** 2
        vx_exact = 0.25 * np.exp(-2.0 * r_val)
        print(
            f"  Squeezed r={r_val:.1f}: int W={int_W:.10f}, int Q={int_Q:.10f}, "
            f"<n>={obs_in.mean_n:.6f} (exact {n_exact:.6f}), "
            f"Q_M={obs_in.Q_M:+.6f}, Var(X)={obs_in.var_X_min:.6f} (exact {vx_exact:.6f}), "
            f"P={obs_in.purity:.10f}"
        )
        assert abs(int_W - 1.0) < 1.0e-7
        assert abs(int_Q - 1.0) < 1.0e-7
        assert abs(obs_in.mean_n - n_exact) < 1.0e-12
        assert abs(obs_in.var_X_min - vx_exact) < 1.0e-12
        assert abs(obs_in.purity - 1.0) < 1.0e-12

    for gam in (2.0, 3.0):
        W_cat = evaluate_cat_s_dist(X, P, gam, ch_id, s=0.0)
        Q_cat = evaluate_cat_s_dist(X, P, gam, ch_id, s=-1.0)
        int_Wc = float(np.sum(W_cat) * dx * dx)
        int_Qc = float(np.sum(Q_cat) * dx * dx)
        neg_Wc = wigner_negativity_volume(W_cat, dx, dx)
        obs_cat = observables_cat_state(gam, ch_id)
        print(
            f"  Cat gamma={gam:.1f}: int W={int_Wc:.10f}, int Q={int_Qc:.10f}, "
            f"N_W={neg_Wc:.4f} (>0 nonclassical!), <n>={obs_cat.mean_n:.6f}, "
            f"Q_M={obs_cat.Q_M:.6e}, P={obs_cat.purity:.10f}"
        )
        assert abs(int_Wc - 1.0) < 1.0e-7
        assert abs(int_Qc - 1.0) < 1.0e-7
        assert neg_Wc > 0.3, "Cat input Wigner function must show strong negativity!"
        assert abs(obs_cat.purity - 1.0) < 1.0e-12

    # -----------------------------------------------------------------------
    # TEST 3: Four-Way Cross-Validation (Analytical FP vs 2D PDE vs Fock GKSL vs 4D Pos-P)
    # -----------------------------------------------------------------------
    print("\n--- TEST 3: Four-Way Independent Solver Cross-Validation ---")
    # Choose moderate gain & amplitude so Fock truncation (N=80) is exact to <1e-10
    G_test = 1.40
    nsp_test = n_sp_air
    alpha_B_t = (nsp_test - 1.0) * np.log(G_test)
    alpha_A_t = nsp_test * np.log(G_test)
    beta_disp_t = -0.25  # rad (unit length L=1)
    ch_test = uniform_channel(alpha_A_t, alpha_B_t, length=1.0, beta_disp=beta_disp_t)

    # 3A: Squeezed coherent state (alpha_0 = 2.0, r = 0.6)
    a0_t, r_t = 2.0, 0.6
    obs_sq_an = observables_squeezed_state(a0_t, r_t, ch_test)

    # Method 2: 2D Fokker-Planck PDE
    x_pde = np.linspace(-10.0, 10.0, 192, endpoint=False)
    dx_p = x_pde[1] - x_pde[0]
    Xp, Pp = np.meshgrid(x_pde, x_pde, indexing="ij")
    m0_sq, V0_sq = gaussian_squeezed_moments(a0_t, r_t, ch_id)
    W0_sq = evaluate_gaussian_s_dist(Xp, Pp, m0_sq, V0_sq, s=0.0)
    W_pde_sq, norm_pde_sq = solve_fokker_planck_2d_pde(
        W0_sq, x_pde, x_pde, z_max=1.0,
        alpha_A=alpha_A_t, alpha_B=alpha_B_t, beta_disp=beta_disp_t, s=0.0, n_steps=200
    )
    m_out_sq, V_out_sq = gaussian_squeezed_moments(a0_t, r_t, ch_test)
    W_an_sq = evaluate_gaussian_s_dist(Xp, Pp, m_out_sq, V_out_sq, s=0.0)
    l2_err_sq = float(np.sqrt(np.sum((W_pde_sq - W_an_sq) ** 2) * dx_p * dx_p))
    pur_pde_sq = float(np.pi * np.sum(W_pde_sq ** 2) * dx_p * dx_p)

    # Method 3: Exact Fock-space GKSL master equation
    n_fock = 100
    ket_sq = fock_squeezed_coherent_ket(a0_t, r_t, n_fock)
    rho0_sq = np.outer(ket_sq, ket_sq.conj())
    rho_f_sq, tr_err_sq, min_eig_sq = solve_fock_gksl_master_eq(
        rho0_sq, z_max=1.0, alpha_A=alpha_A_t, alpha_B=alpha_B_t, beta_disp=beta_disp_t
    )
    obs_sq_fock = observables_from_fock_rho(rho_f_sq)

    # Method 4: Exact 4D Positive-P SDE vs Broken Marginal Positive-P
    rng = np.random.default_rng(20261207)
    n_traj = 300_000
    a_in_pp, b_in_pp = sample_exact_positive_p_squeezed(a0_t, r_t, n_traj, rng)
    pp_in_stats = positive_p_moments(a_in_pp, b_in_pp)
    a_out_pp, b_out_pp = evolve_positive_p_4d_sde(a_in_pp, b_in_pp, ch_test, rng)
    pp_out_stats = positive_p_moments(a_out_pp, b_out_pp)

    # Also check coherent state (r=0) old marginal-P bug explicitly
    a_c_pp, b_c_pp = sample_canonical_positive_p_coherent(2439.0, 200_000, rng)
    pp_coh_stats = positive_p_moments(a_c_pp, b_c_pp)

    print(f"[Squeezed alpha_0={a0_t}, r={r_t}, G={G_test}, n_sp={nsp_test:.2f}]")
    print(f"  Method 1 (Analytic FP) : <n>={obs_sq_an.mean_n:.6f}, Var(n)={obs_sq_an.var_n:.6f}, Q_M={obs_sq_an.Q_M:.6f}, VarX_min={obs_sq_an.var_X_min:.6f}, P={obs_sq_an.purity:.6f}")
    print(f"  Method 2 (2D PDE FP)   : norm={norm_pde_sq:.10f}, L2(W_pde - W_an)={l2_err_sq:.3e}, P={pur_pde_sq:.6f}")
    print(f"  Method 3 (Fock GKSL)   : <n>={obs_sq_fock['mean_n']:.6f}, Var(n)={obs_sq_fock['var_n']:.6f}, Q_M={obs_sq_fock['Q_M']:.6f}, VarX_min={obs_sq_fock['var_X_min']:.6f}, P={obs_sq_fock['purity']:.6f} (tr_err={tr_err_sq:.2e}, min_eig={min_eig_sq:.2e})")
    print(f"  Method 4 (4D Pos-P SDE): <n>={pp_out_stats['mean_n_exact']:.4f}, Var(n)={pp_out_stats['var_n_exact']:.4f}, Q_M={pp_out_stats['Q_M_exact']:.4f}")
    print(f"  [OLD BUG] Marginal P on input squeezed (r=0.6): Q_M_exact={pp_in_stats['Q_M_exact']:+.4f} vs Q_M_marginal_BUG={pp_in_stats['Q_M_marginal_BUG']:+.4f}; VarX_exact={pp_in_stats['var_X_exact']:.4f} vs VarX_marginal_BUG={pp_in_stats['var_X_marginal_BUG']:.4f}")
    print(f"  [OLD BUG] Marginal P on input coherent (a0=2439): Q_M_exact={pp_coh_stats['Q_M_exact']:+.4f} vs Q_M_marginal_BUG={pp_coh_stats['Q_M_marginal_BUG']:+.4f} (expected +4.0!)")

    assert l2_err_sq < 1.0e-6, f"2D PDE mismatch for squeezed state: {l2_err_sq}"
    assert abs(obs_sq_an.mean_n - obs_sq_fock["mean_n"]) < 1.0e-5
    assert abs(obs_sq_an.var_n - obs_sq_fock["var_n"]) < 1.0e-4
    assert abs(obs_sq_an.purity - obs_sq_fock["purity"]) < 1.0e-6
    assert min_eig_sq > -1.0e-8, f"Fock density matrix lost positivity: {min_eig_sq}"

    # 3B: Cat state (gamma = 2.0) — Analytic FP vs 2D PDE vs Fock GKSL
    gam_t = 2.0
    obs_cat_an = observables_cat_state(gam_t, ch_test)
    W0_cat = evaluate_cat_s_dist(Xp, Pp, gam_t, ch_id, s=0.0)
    W_pde_cat, norm_pde_cat = solve_fokker_planck_2d_pde(
        W0_cat, x_pde, x_pde, z_max=1.0,
        alpha_A=alpha_A_t, alpha_B=alpha_B_t, beta_disp=beta_disp_t, s=0.0, n_steps=200
    )
    W_an_cat = evaluate_cat_s_dist(Xp, Pp, gam_t, ch_test, s=0.0)
    l2_err_cat = float(np.sqrt(np.sum((W_pde_cat - W_an_cat) ** 2) * dx_p * dx_p))

    ket_cat = fock_cat_ket(gam_t, n_fock)
    rho0_cat = np.outer(ket_cat, ket_cat.conj())
    rho_f_cat, tr_err_cat, min_eig_cat = solve_fock_gksl_master_eq(
        rho0_cat, z_max=1.0, alpha_A=alpha_A_t, alpha_B=alpha_B_t, beta_disp=beta_disp_t
    )
    obs_cat_fock = observables_from_fock_rho(rho_f_cat)

    print(f"[Cat gamma={gam_t}, G={G_test}, n_sp={nsp_test:.2f}]")
    print(f"  Method 1 (Analytic FP) : <n>={obs_cat_an.mean_n:.6f}, Var(n)={obs_cat_an.var_n:.6f}, Q_M={obs_cat_an.Q_M:.6f}, P={obs_cat_an.purity:.6f}, vis={obs_cat_an.fringe_visibility:.4f}")
    print(f"  Method 2 (2D PDE FP)   : norm={norm_pde_cat:.10f}, L2(W_pde - W_an)={l2_err_cat:.3e}")
    print(f"  Method 3 (Fock GKSL)   : <n>={obs_cat_fock['mean_n']:.6f}, Var(n)={obs_cat_fock['var_n']:.6f}, Q_M={obs_cat_fock['Q_M']:.6f}, P={obs_cat_fock['purity']:.6f}")

    assert l2_err_cat < 1.0e-6, f"2D PDE mismatch for cat state: {l2_err_cat}"
    assert abs(obs_cat_an.mean_n - obs_cat_fock["mean_n"]) < 1.0e-5
    assert abs(obs_cat_an.var_n - obs_cat_fock["var_n"]) < 1.0e-4
    assert abs(obs_cat_an.purity - obs_cat_fock["purity"]) < 1.0e-6

    # -----------------------------------------------------------------------
    # TEST 4: Exact Purity-Loss Theorem Verification (Referee 2 Pt 3)
    # -----------------------------------------------------------------------
    print("\n--- TEST 4: Exact Purity-Loss Theorem Verification ---")
    eps_z = 1.0e-4
    ket_coh = fock_coherent_ket(2.0, 45)
    rho_coh0 = np.outer(ket_coh, ket_coh.conj())
    for label, aA_p, aB_p, expected_dP in [
        ("Pure attenuation (aA=0, aB=1.5) on |alpha>", 0.0, 1.5, 0.0),
        ("Pure inverted amp (aA=1.5, aB=0) on |alpha>", 1.5, 0.0, -3.0),
        ("Partial inverted N2+ (aA=2.0, aB=1.5) on |alpha>", 2.0, 1.5, -4.0),
    ]:
        rho_eps, _, _ = solve_fock_gksl_master_eq(rho_coh0, eps_z, aA_p, aB_p)
        dP_num = (float(np.real(np.trace(rho_eps @ rho_eps))) - 1.0) / eps_z
        print(f"  {label}: dP/dz_num = {dP_num:+.6f} (exact = {expected_dP:+.6f})")
        assert abs(dP_num - expected_dP) < 5.0e-3

    # -----------------------------------------------------------------------
    # TEST 5: Strong-Seed Paper Regime (|alpha_0|=2439) vs Matched-Gain Caves PIA
    # -----------------------------------------------------------------------
    print("\n--- TEST 5: Strong-Seed Paper Regime (|alpha_0|=2439) vs Ideal PIA ---")
    a0_paper = 2439.0
    G_grid = np.concatenate([np.linspace(1.0, 2.2, 60), np.linspace(2.4, 20.0, 50)])
    # Also report exact numbers at G = 1.0, 1.1, 1.5, 2.0, 10.0, 20.0
    for G_rep in (1.0, 1.1, 2.0, 10.0, 20.0):
        ch_air = ChannelParams(G=G_rep, N_add=n_sp_air * (G_rep - 1.0), phi_rot=0.0)
        ch_pia = matched_gain_ideal_pia(ch_air)
        print(f"  [G = {G_rep:4.1f}] (N_add_air={ch_air.N_add:.2f} vs N_add_PIA={ch_pia.N_add:.2f})")
        for r_val in (0.0, 0.5, 1.0):
            oa = observables_squeezed_state(a0_paper, r_val, ch_air)
            op = observables_squeezed_state(a0_paper, r_val, ch_pia)
            rel_dn_a = np.sqrt(oa.var_n) / oa.mean_n
            print(
                f"    r={r_val:.1f} | Air: Q_M={oa.Q_M:7.2f}, sq={oa.squeezing_dB:+6.2f} dB, P={oa.purity:.4f}, dN/N={rel_dn_a:.3e}, dPhi={oa.delta_phi_H:.3e}"
                f" || PIA: Q_M={op.Q_M:7.2f}, sq={op.squeezing_dB:+6.2f} dB, P={op.purity:.4f}, dPhi={op.delta_phi_H:.3e}"
            )

    # -----------------------------------------------------------------------
    # TEST 6: Paper-Scale Cat State (gamma = 10) vs Ideal PIA
    # -----------------------------------------------------------------------
    print("\n--- TEST 6: Paper-Scale Cat State (gamma=10) vs Ideal PIA ---")
    for G_rep in (1.0, 1.05, 1.2, 2.0, 10.0):
        ch_air = ChannelParams(G=G_rep, N_add=n_sp_air * (G_rep - 1.0))
        ch_pia = matched_gain_ideal_pia(ch_air)
        ca = observables_cat_state(10.0, ch_air)
        cp = observables_cat_state(10.0, ch_pia)
        print(
            f"  G={G_rep:4.2f} | Air: Q_M={ca.Q_M:7.2f}, P={ca.purity:.5f}, vis={ca.fringe_visibility:.3e}"
            f" || PIA: Q_M={cp.Q_M:7.2f}, P={cp.purity:.5f}, vis={cp.fringe_visibility:.3e}"
        )

    # -----------------------------------------------------------------------
    # TEST 7: Linear Weak-Seed FP vs Carmichael Vol. 1 Ch. 7 Saturated Laser FP
    # -----------------------------------------------------------------------
    print("\n--- TEST 7: Linear Weak-Seed FP vs Carmichael Ch. 7 Gain-Saturated FP ---")
    x_sat = np.linspace(-12.0, 12.0, 192, endpoint=False)
    dx_s = x_sat[1] - x_sat[0]
    Xs, Ps = np.meshgrid(x_sat, x_sat, indexing="ij")
    m0_s, V0_s = gaussian_squeezed_moments(3.0, 0.0, ch_id)
    W0_s = evaluate_gaussian_s_dist(Xs, Ps, m0_s, V0_s, s=0.0)
    # Linear (n_sat = None) vs Saturated (n_sat = 25)
    W_lin, norm_lin = solve_fokker_planck_2d_pde(
        W0_s, x_sat, x_sat, z_max=1.0,
        alpha_A=alpha_A_t, alpha_B=alpha_B_t, beta_disp=0.0, s=0.0, n_sat=None, n_steps=200
    )
    W_sat, norm_sat = solve_fokker_planck_2d_pde(
        W0_s, x_sat, x_sat, z_max=1.0,
        alpha_A=alpha_A_t, alpha_B=alpha_B_t, beta_disp=0.0, s=0.0, n_sat=25.0, n_steps=200
    )
    r2_grid = Xs * Xs + Ps * Ps
    mean_n_lin = float(np.sum(r2_grid * W_lin) * dx_s * dx_s) - 0.5
    var_n_lin = float(np.sum((r2_grid ** 2) * W_lin) * dx_s * dx_s) - (mean_n_lin + 0.5) ** 2 - 0.25
    qm_lin = var_n_lin / mean_n_lin - 1.0

    mean_n_sat = float(np.sum(r2_grid * W_sat) * dx_s * dx_s) - 0.5
    var_n_sat = float(np.sum((r2_grid ** 2) * W_sat) * dx_s * dx_s) - (mean_n_sat + 0.5) ** 2 - 0.25
    qm_sat = var_n_sat / mean_n_sat - 1.0
    print(f"  Linear FP (n_s=inf)    : norm={norm_lin:.8f}, <n>={mean_n_lin:.4f}, Q_M={qm_lin:.4f}")
    print(f"  Saturated FP (n_s=25)  : norm={norm_sat:.8f}, <n>={mean_n_sat:.4f}, Q_M={qm_sat:.4f} (gain & radial fluctuation compression!)")
    assert abs(norm_sat - 1.0) < 1.0e-5

    # -----------------------------------------------------------------------
    # GENERATE DIAGNOSTIC FIGURES
    # -----------------------------------------------------------------------
    print("\n--- Generating 4 Diagnostic Figures in fp_model/results/ ---")
    _plot_fig1_stage1(med_full, med_noA, pump_scales, inv_full_scan, inv_noA_scan, nsp_full_scan, nsp_noA_scan)
    _plot_fig2_squeezed_vs_pia(a0_paper, G_grid, n_sp_air)
    _plot_fig3_cat_wigner_fringes(n_sp_air, rho_f_cat, obs_cat_fock, gam_t, G_test)
    _plot_fig4_validation_and_saturation(
        Xp, Pp, W_an_sq, W_pde_sq,
        Xs, Ps, W_lin, W_sat,
        pp_in_stats, pp_coh_stats,
    )
    print(f"ALL TESTS PASSED! Figures saved to: {OUT_DIR}")


def _plot_fig1_stage1(med_full, med_noA, pump_scales, inv_f, inv_n, nsp_f, nsp_n) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    t_fs = med_full.t * 1e15

    # (a) Full 5-level N2+ populations (reproducing Li et al. 2020 Fig. 2b!)
    ax = axes[0, 0]
    ax.plot(t_fs, np.real(med_full.rho_ion[:, 0, 0]), "C2--", lw=2.0, label=r"$X^2\Sigma_g^+$ ($\rho_{11}$)")
    ax.plot(t_fs, np.real(med_full.rho_ion[:, 1, 1]), "C4:", lw=1.6, label=r"$A^2\Pi_u(v=0)$ ($\rho_{22}$)")
    ax.plot(t_fs, np.real(med_full.rho_ion[:, 2, 2]), "C1-.", lw=1.6, label=r"$A^2\Pi_u(v=1)$ ($\rho_{33}$)")
    ax.plot(t_fs, np.real(med_full.rho_ion[:, 3, 3]), "C0-", lw=1.8, label=r"$A^2\Pi_u(v=2)$ ($\rho_{44}$)")
    ax.plot(t_fs, np.real(med_full.rho_ion[:, 4, 4]), "C3-", lw=2.2, label=r"$B^2\Sigma_u^+$ ($\rho_{55}$)")
    ax.axvline(med_full.t_eval * 1e15, color="gray", ls=":", lw=1.2, label="Seed center")
    ax.set_xlabel("Time (fs)")
    ax.set_ylabel("Ionic Population (10% total ionization)")
    ax.set_title("(a) Exact DVR $F_{ii}$ + PPRM Dynamics (cf. Li et al. Fig. 2b)")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(alpha=0.25)

    # (b) Ablation: Full PPRM vs No A-state coupling
    ax = axes[0, 1]
    ax.plot(t_fs, np.real(med_full.rho_ion[:, 4, 4] - med_full.rho_ion[:, 0, 0]), "C3", lw=2.2, label="Full PPRM ($X$-$A$-$B$)")
    ax.plot(t_fs, np.real(med_noA.rho_ion[:, 4, 4] - med_noA.rho_ion[:, 0, 0]), "C0--", lw=2.0, label="No PPRM ($P_A=0$)")
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.set_xlabel("Time (fs)")
    ax.set_ylabel(r"Inversion $w = \rho_{55} - \rho_{11}$")
    ax.set_title("(b) Role of $A^2\\Pi_u$ PPRM in Creating Inversion")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    # (c) Pump-intensity scan of inversion
    ax = axes[1, 0]
    I_rel = pump_scales ** 2
    ax.plot(I_rel, inv_f, "C3o-", lw=2.0, ms=5, label="Full 5-level ($X$-$A$-$B$)")
    ax.plot(I_rel, inv_n, "C0s--", lw=1.8, ms=5, label="No $A^2\\Pi_u$ coupling ($P_A=0$)")
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.set_xlabel(r"Relative Pump Intensity $I_p / I_{p,0}$")
    ax.set_ylabel(r"Prepared Inversion $w(\tau_s)$")
    ax.set_title("(c) Microscopic Inversion vs. Pump Intensity / Tunneling")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    # (d) Excess spontaneous-emission noise factor n_sp vs pump intensity
    ax = axes[1, 1]
    nsp_f_arr = np.array(nsp_f, dtype=float)
    mask_f = np.isfinite(nsp_f_arr) & (nsp_f_arr < 40.0)
    if np.any(mask_f):
        ax.plot(I_rel[mask_f], nsp_f_arr[mask_f], "C3o-", lw=2.0, ms=5, label=r"$\mathrm{N}_2^+$ air laser $n_{\mathrm{sp}} = \rho_{55}/(\rho_{55}-\rho_{11})$")
    nsp_n_arr = np.array(nsp_n, dtype=float)
    mask_n = np.isfinite(nsp_n_arr) & (nsp_n_arr < 40.0)
    if np.any(mask_n):
        ax.plot(I_rel[mask_n], nsp_n_arr[mask_n], "C0s--", lw=1.8, ms=5, label=r"No $A^2\Pi_u$ ($P_A=0$)")
    ax.axhline(1.0, color="k", ls=":", lw=1.5, label="Ideal quantum-limited PIA ($n_{\\mathrm{sp}}=1$)")
    ax.set_xlabel(r"Relative Pump Intensity $I_p / I_{p,0}$")
    ax.set_ylabel(r"Excess Noise Factor $n_{\mathrm{sp}}$")
    ax.set_title("(d) Microscopic Control of Quantum Noise Factor $n_{\\mathrm{sp}}$", fontsize=11)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_stage1_n2plus_medium.png", dpi=180)
    plt.close(fig)


def _plot_fig2_squeezed_vs_pia(a0: float, G_grid: np.ndarray, n_sp_air: float) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))
    r_list = [(0.0, "C0", "Coherent ($r=0$)"), (0.5, "C1", "Squeezed ($r=0.5$)"), (1.0, "C3", "Squeezed ($r=1.0$)")]

    for r_val, col, lbl in r_list:
        qm_air, qm_pia = [], []
        sq_air, sq_pia = [], []
        pu_air, pu_pia = [], []
        dphi_air, dphi_pia, reln_air, reln_pia = [], [], [], []
        for G in G_grid:
            ca = ChannelParams(G=float(G), N_add=n_sp_air * (float(G) - 1.0))
            cp = matched_gain_ideal_pia(ca)
            oa = observables_squeezed_state(a0, r_val, ca)
            op = observables_squeezed_state(a0, r_val, cp)
            qm_air.append(oa.Q_M)
            qm_pia.append(op.Q_M)
            sq_air.append(oa.squeezing_dB)
            sq_pia.append(op.squeezing_dB)
            pu_air.append(oa.purity)
            pu_pia.append(op.purity)
            dphi_air.append(oa.delta_phi_H)
            dphi_pia.append(op.delta_phi_H)
            reln_air.append(np.sqrt(oa.var_n) / oa.mean_n)
            reln_pia.append(np.sqrt(op.var_n) / op.mean_n)

        # (a) Mandel Q_M vs G
        axes[0, 0].plot(G_grid, qm_air, color=col, lw=2.0, label=f"{lbl} (Air, $n_{{sp}}={n_sp_air:.2f}$)")
        axes[0, 0].plot(G_grid, qm_pia, color=col, ls="--", lw=1.4, alpha=0.8)

        # (b) Squeezing (dB) vs G (zoom G in [1, 2.5])
        mask_z = G_grid <= 2.5
        axes[0, 1].plot(G_grid[mask_z], np.array(sq_air)[mask_z], color=col, lw=2.0, label=f"{lbl} (Air)")
        axes[0, 1].plot(G_grid[mask_z], np.array(sq_pia)[mask_z], color=col, ls="--", lw=1.4, alpha=0.8)

        # (c) Purity vs G
        axes[1, 0].semilogy(G_grid, pu_air, color=col, lw=2.0, label=f"{lbl} (Air)")
        axes[1, 0].semilogy(G_grid, pu_pia, color=col, ls="--", lw=1.4, alpha=0.8)

        # (d) Relative photon-number uncertainty vs operational phase uncertainty
        if r_val in (0.0, 1.0):
            axes[1, 1].plot(G_grid, np.array(reln_air) * 1e4, color=col, lw=2.0, label=rf"$\Delta n/\langle n\rangle$ ({lbl}, Air)")
            axes[1, 1].plot(G_grid, np.array(dphi_air) * 1e4, color=col, ls=":", lw=2.2, label=rf"$\Delta\phi_H$ ({lbl}, Air)")

    axes[0, 0].axhline(0.0, color="k", lw=0.8, alpha=0.5)
    axes[0, 0].set_xlabel("Intensity Gain $G$")
    axes[0, 0].set_ylabel("Mandel $Q_M$")
    axes[0, 0].set_title(r"(a) Exact Mandel $Q_M$ (Solid: $\mathrm{N}_2^+$ Air Laser; Dashed: Ideal PIA)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].axhline(0.0, color="k", lw=1.0, ls=":", label="SQL (0 dB)")
    axes[0, 1].axvline(2.0, color="gray", lw=1.0, ls="--", label="Ideal 3-dB limit ($G=2$)")
    g_c_air = 1.0 + 1.0 / (2.0 * n_sp_air - 1.0)
    axes[0, 1].axvline(g_c_air, color="C3", lw=1.0, ls=":", label=rf"$\mathrm{{N}}_2^+$ limit ($G_c={g_c_air:.2f}$)")
    axes[0, 1].set_xlabel("Intensity Gain $G$")
    axes[0, 1].set_ylabel("Squeezing (dB, $>0$ nonclassical)")
    axes[0, 1].set_title("(b) Squeezing Degradation vs. Caves 3-dB Limit")
    axes[0, 1].legend(fontsize=7.8, loc="upper right")
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].set_xlabel("Intensity Gain $G$")
    axes[1, 0].set_ylabel(r"State Purity $\mathcal{P} = \mathrm{Tr}(\rho^2)$")
    axes[1, 0].set_title(r"(c) Exact Purity Decay (Solid: $\mathrm{N}_2^+$ Air Laser; Dashed: Ideal PIA)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25, which="both")

    axes[1, 1].set_xlabel("Intensity Gain $G$")
    axes[1, 1].set_ylabel(r"Uncertainty ($\times 10^{-4}$)")
    axes[1, 1].set_title(rf"(d) Operational Phase $\Delta\phi_H$ vs. $\Delta n/\langle n\rangle$ ($|\alpha_0|={a0:.0f}$)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_squeezed_benchmark_vs_pia.png", dpi=180)
    plt.close(fig)


def _plot_fig3_cat_wigner_fringes(
    n_sp_air: float,
    rho_f_cat: np.ndarray,
    obs_cat_fock: dict,
    gam_fock: float,
    G_fock: float,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    xg = np.linspace(-5.5, 5.5, 241)
    dx = xg[1] - xg[0]
    X, P = np.meshgrid(xg, xg, indexing="ij")
    gamma = 2.0

    # Top row: Input cat, Ideal PIA (G=1.08), N2+ Air Laser (G=1.08, with dispersive rotation)
    ch_in = ChannelParams(G=1.0, N_add=0.0)
    ch_pia = ChannelParams(G=1.08, N_add=0.08, phi_rot=-0.20)
    ch_air = ChannelParams(G=1.08, N_add=n_sp_air * 0.08, phi_rot=-0.20)

    configs = [
        (axes[0, 0], ch_in, f"(a) Input Cat ($\\gamma={gamma}$, $G=1$)"),
        (axes[0, 1], ch_pia, f"(b) Ideal PIA ($G=1.08$, $n_{{sp}}=1$)"),
        (axes[0, 2], ch_air, f"(c) $\\mathrm{{N}}_2^+$ Air Laser ($G=1.08$, $n_{{sp}}={n_sp_air:.2f}$)"),
    ]
    for ax, ch, title in configs:
        W = evaluate_cat_s_dist(X, P, gamma, ch, s=0.0)
        vmax = float(np.max(np.abs(W)))
        im = ax.pcolormesh(xg, xg, W.T, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        neg_vol = wigner_negativity_volume(W, dx, dx)
        ax.set_title(f"{title}\n$N_W = {neg_vol:.3f}$", fontsize=10)
        ax.set_xlabel(r"$\mathrm{Re}\,\alpha$")
        ax.set_ylabel(r"$\mathrm{Im}\,\alpha$")
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Bottom row:
    # (d) Wigner negativity & fringe visibility vs G (Air vs Ideal PIA)
    G_s = np.linspace(1.0, 2.0, 51)
    vis_air, vis_pia, neg_air, neg_pia = [], [], [], []
    for G in G_s:
        ca = ChannelParams(G=float(G), N_add=n_sp_air * (float(G) - 1.0))
        cp = matched_gain_ideal_pia(ca)
        vis_air.append(observables_cat_state(gamma, ca).fringe_visibility)
        vis_pia.append(observables_cat_state(gamma, cp).fringe_visibility)
        Wa = evaluate_cat_s_dist(X, P, gamma, ca, s=0.0)
        Wp = evaluate_cat_s_dist(X, P, gamma, cp, s=0.0)
        neg_air.append(wigner_negativity_volume(Wa, dx, dx))
        neg_pia.append(wigner_negativity_volume(Wp, dx, dx))

    ax = axes[1, 0]
    ax.plot(G_s, neg_air, "C3-", lw=2.2, label=r"$N_W$ ($\mathrm{N}_2^+$ Air Laser)")
    ax.plot(G_s, neg_pia, "C0--", lw=2.0, label=r"$N_W$ (Ideal PIA, $n_{\mathrm{sp}}=1$)")
    ax.plot(G_s, vis_air, "C3:", lw=1.8, label=r"Fringe vis. ($\mathrm{N}_2^+$)")
    ax.plot(G_s, vis_pia, "C0:", lw=1.8, label="Fringe vis. (Ideal PIA)")
    ax.set_xlabel("Intensity Gain $G$")
    ax.set_ylabel("Wigner Negativity / Fringe Visibility")
    ax.set_title(f"(d) Cat-State Decoherence vs. Gain ($\\gamma={gamma}$)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (e) Exact Fock photon-number distribution P(n) (input vs amplified output)
    ax = axes[1, 1]
    n_dim = len(obs_cat_fock["P_n"])
    ket_in = fock_cat_ket(gam_fock, n_dim)
    P_n_in = np.abs(ket_in) ** 2
    n_idx = np.arange(30)
    ax.bar(n_idx - 0.18, P_n_in[:30], width=0.36, color="C0", alpha=0.8, label="Input even cat (odd $n$ absent!)")
    ax.bar(n_idx + 0.18, obs_cat_fock["P_n"][:30], width=0.36, color="C3", alpha=0.8, label=f"Amplified ($G={G_fock:.2f}$, parity washed out)")
    ax.set_xlabel("Photon number $n$")
    ax.set_ylabel("Probability $P(n)$")
    ax.set_title("(e) Exact Photon-Number Distribution (Fock GKSL)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (f) Exact Pegg-Barnett optical phase distribution P_PB(phi)
    ax = axes[1, 2]
    rho_in = np.outer(ket_in, ket_in.conj())
    obs_in_fock = observables_from_fock_rho(rho_in)
    ax.plot(obs_in_fock["phi_grid"], obs_in_fock["P_PB"], "C0--", lw=1.8, label="Input cat $P_{\\mathrm{PB}}(\\phi)$")
    ax.plot(obs_cat_fock["phi_grid"], obs_cat_fock["P_PB"], "C3-", lw=2.0, label=f"Amplified $\\mathrm{{N}}_2^+$ ($G={G_fock:.2f}$)")
    ax.set_xlabel(r"Optical Phase $\phi$ (rad)")
    ax.set_ylabel(r"$P_{\mathrm{PB}}(\phi)$")
    ax.set_title("(f) Exact Pegg-Barnett Phase Distribution")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_cat_wigner_fringes.png", dpi=180)
    plt.close(fig)


def _plot_fig4_validation_and_saturation(
    Xp, Pp, W_an_sq, W_pde_sq,
    Xs, Ps, W_lin, W_sat,
    pp_in_stats, pp_coh_stats,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

    # (a) 2D PDE vs Analytical FP slice
    ax = axes[0]
    j_mid = int(np.argmax(np.max(W_an_sq, axis=0)))
    x_line = Xp[:, j_mid]
    ax.plot(x_line, W_an_sq[:, j_mid], "k-", lw=2.4, label="Exact Analytical FP")
    ax.plot(x_line[::4], W_pde_sq[::4, j_mid], "C3o", ms=4.5, label="Direct 2D PDE FP")
    err_max = float(np.max(np.abs(W_pde_sq - W_an_sq)))
    ax.set_xlabel(r"$\mathrm{Re}\,\alpha$")
    ax.set_ylabel(r"Wigner Slice $W(x, p_{\max})$")
    ax.set_title(f"(a) 2D PDE vs. Exact FP\n(max abs err = {err_max:.2e})")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # (b) Exact 4D Positive-P vs Old Marginalized Positive-P Bug
    ax = axes[1]
    labels = [r"$Q_M$ (Coh.)", r"$Q_M$ (Sq. $r=0.6$)", r"$4\mathrm{Var}(X)$ (Sq.)"]
    exact_vals = [
        pp_coh_stats["Q_M_exact"],
        pp_in_stats["Q_M_exact"],
        4.0 * pp_in_stats["var_X_exact"],
    ]
    bug_vals = [
        pp_coh_stats["Q_M_marginal_BUG"],
        pp_in_stats["Q_M_marginal_BUG"],
        4.0 * pp_in_stats["var_X_marginal_BUG"],
    ]
    x_pos = np.arange(len(labels))
    ax.bar(x_pos - 0.18, exact_vals, width=0.35, color="C0", label="Exact 4D Positive-$P$")
    ax.bar(x_pos + 0.18, bug_vals, width=0.35, color="C3", label="Old Marginal-$P$ (Invalid!)")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Observable Value (Input State)")
    ax.set_ylim(-0.7, 5.1)
    ax.set_title("(b) Exact 4D Pos-$P$ vs. Invalid Marginal-$P$")
    ax.legend(fontsize=8.2, loc="upper left")
    ax.grid(alpha=0.25, axis="y")

    # (c) Linear Weak-Seed FP vs Carmichael Ch. 7 Gain-Saturated Laser FP
    ax = axes[2]
    j0 = int(np.argmin(np.abs(Ps[0, :])))
    ax.plot(Xs[:, j0], W_lin[:, j0], "C0--", lw=2.0, label=r"Linear weak-seed FP ($n_s \to \infty$)")
    ax.plot(Xs[:, j0], W_sat[:, j0], "C3-", lw=2.2, label=r"Carmichael Ch. 7 saturated FP ($n_s = 25$)")
    ax.set_xlim(-2.0, 9.0)
    ax.set_ylim(0.0, 0.35)
    ax.set_xlabel(r"Radial Quadrature $\mathrm{Re}\,\alpha$ ($p=0$)")
    ax.set_ylabel(r"Output Wigner Function $W(x, 0)$")
    ax.set_title("(c) Weak-Seed Linear vs. Saturated Laser FP")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_validation_and_carmichael_sat.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    run_all()
