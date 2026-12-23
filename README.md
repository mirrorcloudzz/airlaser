# Light Field Evolution in $\mathrm{N}_2^+$ Air-Laser System (NJP-120597 Revision)

Manuscript source files, response letter, and rigorous open-quantum-system / Fokker–Planck simulation suite for the *New Journal of Physics* revision of **"Light field evolution in $\mathrm{N}_2^+$ air-laser system"** (Dong *et al.*).

## Repository Contents

### Revised Manuscript & Response Letter
- `manuscript_njp.tex` / `manuscript_njp.pdf` — Revised manuscript (Clean version, 19 pages).
- `manuscript_njp_marked.tex` / `manuscript_njp_marked.pdf` — Synchronized marked manuscript highlighting all revised/added content in blue (19 pages).
- `Response_to_Referees_NJP120597.tex` / `Response_to_Referees_NJP120597.pdf` — Point-by-point response letter to the Editor and Referees 1–3 (9 pages).
- `manuscript.bib`, `iopjournal.cls`, `apsrev4-2.bst` — Bibliography and IOP Publishing class/style files.
- `Fig1.png`, `Fig2_medium.png`, `Fig3_squeezed.png`, `Fig4_cat_wigner.png`, `Fig5_validation_sat.png` — 300-DPI publication figures.
- `manuscript_njp_orig.tex` and historical drafts (`manuscriptV*.tex`, `replyletter/`, `revision comments.pdf`) — Preserved archive of the original submission and review history.

### Computational Suite (`fp_model/`)
Two-stage CPTP open-quantum-system and $s$-ordered Fokker–Planck solver calibrated with zero free parameters to Li *et al.*, *Opt. Lett.* **45**, 6587 (2020) and its Supplement 1:
- `fp_model/params.py` — Physical constants and microscopic $\mathrm{N}_2/\mathrm{N}_2^+$ parameters (ab initio DVR branching ratios, dipole moments, relaxation rates, pulse timing).
- `fp_model/medium_mbe.py` — Stage 1 six-level optical Bloch + ADK tunneling ionization solver with full relaxation $\mathcal{L}\hat{\rho}$ and $X^2\Sigma_g^+$–$A^2\Pi_u$–$B^2\Sigma_u^+$ PPRM dynamics.
- `fp_model/fokker_planck.py` — Stage 2 exact $s$-ordered Fokker–Planck propagator ($P, W, Q$), CFL-controlled 2D RK4 pseudospectral FFT PDE solver (linear and Carmichael Vol. 1 Ch. 7 gain-saturated extension), exact Fock-space GKSL master-equation solver, and exact 4D doubled positive-$P$ Itô SDE solver.
- `fp_model/observables.py` — Exact photon-number moments ($Q_M$, Fock $P(n)$), quadrature squeezing (dB), purity $\mathcal{P}$, Kenfack–Życzkowski Wigner negativity $N_W$, operational heterodyne Husimi-$Q$ phase $P_Q(\phi)$, Holevo phase uncertainty $\Delta\phi_H$, and canonical Pegg–Barnett phase $P_{\mathrm{PB}}(\phi)$.
- `fp_model/run_benchmarks.py` / `fp_model/benchmark.log` — 7-test cross-validation suite (analytical FP vs. 2D PDE vs. Fock GKSL vs. 4D positive-$P$ SDE, purity theorem, matched-gain ideal PIA benchmarks, and gain saturation).
- `fp_model/generate_manuscript_figures.py` — Reproduces `Fig2_medium.png` through `Fig5_validation_sat.png`.
- `fp_model/THEORY.md` — Mathematical summary of the two-stage theoretical framework.

## Reproducing Benchmarks & Figures

```bash
# Run full 7-test verification & benchmark suite (requires numpy, scipy, matplotlib)
python -m fp_model.run_benchmarks

# Regenerate publication figures Fig2-Fig5 at 300 DPI
python fp_model/generate_manuscript_figures.py
```

## Compiling Manuscripts

```bash
pdflatex manuscript_njp.tex && bibtex manuscript_njp && pdflatex manuscript_njp.tex && pdflatex manuscript_njp.tex
pdflatex manuscript_njp_marked.tex && bibtex manuscript_njp_marked && pdflatex manuscript_njp_marked.tex && pdflatex manuscript_njp_marked.tex
pdflatex Response_to_Referees_NJP120597.tex && pdflatex Response_to_Referees_NJP120597.tex
```
