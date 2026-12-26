# Rigorous Fokker–Planck Computational Model for Quantum-State Evolution in the $\mathrm{N}_2^+$ Air-Laser System

## 1. Eliminated Approximations & Errors (Audit vs. Original Manuscript)

| Item in `manuscript_njp.tex` | Why It Is Invalid | Replacement in New Model |
| :--- | :--- | :--- |
| **Eq. (12)**: Marginalizing doubled positive-$P$ $P(\alpha) = \int d^2\beta\,P(\alpha,\beta^*)$ and treating it as diagonal Glauber–Sudarshan $P$ | For a coherent state ($r=0$), gives a displaced thermal state with $\bar{n}_{\mathrm{th}}=2$ and $Q_M\approx 4 \neq 0$; for squeezed states, forces $\langle\Delta\hat{X}^2\rangle = 1 + \frac{1}{4}e^{-2r} > 1$ (zero squeezing); for cat states ($\gamma=10$), suppresses quantum interference by $e^{-3\gamma^2/2}\approx 10^{-65}$. | **Eliminated completely.** Replaced by exact $s$-ordered Fokker–Planck equations (Wigner $W$, Husimi $Q$, Glauber–Sudarshan $P$) + exact 4D doubled positive-$P$ SDE (retaining both $\alpha$ and $\beta^*$) + exact Fock-space GKSL verification. |
| **Eq. (11)**: Kernel $\frac{\lvert\alpha\rangle\langle\beta\rvert}{\langle\alpha\rvert\beta\rangle}$ | $\mathrm{Tr}\!\left(\frac{\lvert\alpha\rangle\langle\beta\rvert}{\langle\alpha\rvert\beta\rangle}\right) = \frac{\langle\beta\rvert\alpha\rangle}{\langle\alpha\rvert\beta\rangle} \neq 1$. | Corrected to $\frac{\lvert\alpha\rangle\langle\beta\rvert}{\langle\beta\rvert\alpha\rangle}$. |
| **Eqs. (16), (17), (20), (21)**: Missing $1/2$ & wrong sign in $\hat{S}(r)$; extra $\cosh(r)$ in Eq. (17) ($\int P=\operatorname{sech}r$); missing $\pi$ in Eq. (21) ($\int P=\pi$). | Breaks trace normalization and state reconstruction. | All input and output distributions are derived independently from first principles and unit-tested to $\int d^2\alpha\,W(\alpha) = 1$ (machine precision) and exact input moments ($\langle n\rangle, \mathrm{Var}(n), Q_M, \Delta X^2$). |
| **Eq. (13) & Appendix A (Eqs. 22–29)**: Deterministic coherent-state amplification $\lvert\alpha\rangle \to \lvert\alpha'\rangle$ + 1st-order Euler mixed-state purity proof | Deterministic noiseless amplification ($\lvert g\rvert > 1$) violates $[\hat{a},\hat{a}^\dagger]=1$ and is **not CPTP** (Caves' theorem); Eq. (29) gives unit purity if conditional outputs coincide. | Derived **exact 2nd-order Born–Markov GKSL (Lindblad) master equation** from joint light–matter unitary dynamics, mathematically guaranteeing CPTP, commutation preservation, and an exact purity-loss theorem. |
| **Disconnected Stage 1 & Stage 2**: Eqs. (1)–(6) five-level $\mathrm{N}_2^+$ + tunneling $\hat{T}$ decoupled from amplification results | Obscures what is unique to $\mathrm{N}_2^+$ air lasing vs. a generic amplifier. | Stage 1 full five-level Maxwell–Bloch equations directly supply $\rho_{11}, \rho_{55}, \rho_{51}^{(p)}$ into Stage 2's $\alpha_A, \alpha_B, \beta_{\mathrm{disp}}, \xi$, and excess spontaneous-emission noise factor $n_{\mathrm{sp}} = \rho_{55}/(\rho_{55}-\rho_{11})$. |

---

## 2. Two-Stage Coupled Theoretical Framework

### Stage 1: Microscopic Five-Level $\mathrm{N}_2^+$ Plasma Medium Preparation
Neutral $\mathrm{N}_2$ ($|0\rangle$) is tunnel-ionized by the strong 800-nm pump field $E_p(t)$ into the five-level $\mathrm{N}_2^+$ ionic manifold:
- $|1\rangle$: $X^2\Sigma_g^+(v=0)$
- $|2\rangle, |3\rangle, |4\rangle$: $A^2\Pi_u(v=0,1,2)$ coupled to $|1\rangle$ via $\Omega_p = P_A E_p/\hbar$
- $|5\rangle$: $B^2\Sigma_u^+(v=0)$ coupled to $|1\rangle$ off-resonantly via $\Omega_f = P_B E_p/\hbar$ (pump) and resonantly via the quantized 400-nm seed mode $\hat{a}$

In the pump-driven rotating frame, the molecular density matrix obeys
$$\dot{\rho}_{00} = -W(t)\rho_{00}, \qquad \dot{\rho}_{\mathrm{other}} = F_{\mathrm{other}} W(t)\rho_{00}, \qquad \partial_t \hat{\rho}_{\mathrm{ion}} = \frac{1}{i\hbar}[\hat{H}_0 + \hat{H}_I^{(p)}, \hat{\rho}_{\mathrm{ion}}] + \hat{T}(t) + \mathcal{L}_{\mathrm{mol}}\hat{\rho}_{\mathrm{ion}},$$
with exact ab-initio DVR Franck–Condon branching ratios from Li et al. (*Opt. Lett.* **45**, 6587 (2020), Supplement 1, Eq. S30):
$$F_{00} = -1, \quad F_{11} = 0.55825,\quad F_{22} = 0.05305,\quad F_{33} = 0.06259,\quad F_{44} = 0.05202,\quad F_{55} = 0.17885,$$
where $\sum_{i=1}^5 F_{ii} = 0.90476$ and $F_{\mathrm{other}} = 0.09524$ accounts for higher vibrational spectator states outside the five-level ionic subspace ($\rho_{00} + \rho_{\mathrm{other}} + \mathrm{Tr}(\hat{\rho}_{\mathrm{ion}}) = 1$ identically), and ADK tunneling rate
$$W(t) = W_0 \exp\!\left(-\frac{2(2I_p)^{3/2}\sqrt{m_e}}{3 e \hbar |E_p(t)|}\right), \qquad E_p(t) = E_{p1}\exp\!\left[-\left(\frac{t-\tau_{p1}}{\sqrt{2}\tau}\right)^2\right],$$
with $\theta = \pi/4$ molecular-axis projection $E_{p1} = \cos(\pi/4)\sqrt{2A_p/(c\epsilon_0)} = 2.418\times 10^{10}\text{ V/m}$ yielding $\sim 10\%$ total ionization ($\rho_{00}\to 0.901$), and collisional/radiative relaxation $\Gamma = 0.042\text{ rad/ps}$, $\Gamma_a = 1.257\times 10^{-4}\text{ rad/ps}$, $\Gamma_b = 6.39\times 10^{-7}\text{ rad/ps}$ (Table S1).

Without the $X^2\Sigma_g^+ \leftrightarrow A^2\Pi_u$ post-ionization population redistribution mechanism (PPRM), pure tunneling ionization gives $\rho_{11} \approx 0.0533 > \rho_{55} \approx 0.0205$ (no inversion). Including full five-level PPRM depletes $|1\rangle$ into $|2,3,4\rangle$, yielding $\rho_{55} = 0.02058 > \rho_{11} = 0.01627$, $w = \rho_{55}-\rho_{11} = +0.00431$, single-pass 391-nm intensity gain $G(L) = 10.80$ over the exact Table S1 length $L = 0.01\text{ mm}$, and the **microscopic excess spontaneous-emission noise factor**
$$n_{\mathrm{sp}} = \frac{\rho_{55}}{\rho_{55} - \rho_{11}} = 4.776.$$

---

### Stage 2: Exact GKSL Master Equation & Spatial Fokker–Planck Equation

#### 2.1 Reduced Optical GKSL Master Equation (CPTP Guaranteed)
Tracing out the uncorrelated $\mathrm{N}_2^+$ molecular ensemble in the weak-seed Born–Markov regime along propagation coordinate $z \in [0, L]$ yields the exact GKSL master equation in the seed rotating frame ($\omega_s$, detuning $\Delta_s = \omega_s - \omega_{51}$, effective coherence bandwidth $\gamma_\perp$):
$$\frac{\partial \hat{\rho}_F}{\partial z} = i\beta_{\mathrm{disp}}(z)[\hat{a}^\dagger \hat{a}, \hat{\rho}_F] + [\xi(z)\hat{a}^\dagger - \xi^*(z)\hat{a}, \hat{\rho}_F] + \alpha_A(z)\,\mathcal{D}[\hat{a}^\dagger]\hat{\rho}_F + \alpha_B(z)\,\mathcal{D}[\hat{a}]\hat{\rho}_F,$$
where $\mathcal{D}[\hat{O}]\rho = \hat{O}\rho\hat{O}^\dagger - \frac{1}{2}\{\hat{O}^\dagger\hat{O}, \rho\}$ and the microscopic coefficients are:
$$\sigma_{\mathrm{eff}}(\Delta) = \frac{2\pi P_{B,\mathrm{eff}}^2}{\hbar \epsilon_0 \lambda_{51}}\frac{\gamma_\perp}{\gamma_\perp^2 + \Delta^2}, \qquad \alpha_A(z) = \sigma_{\mathrm{eff}} n \rho_{55}(z) \ge 0, \qquad \alpha_B(z) = \sigma_{\mathrm{eff}} n \rho_{11}(z) \ge 0,$$
$$\beta_{\mathrm{disp}}(z) = \frac{\Delta}{2\gamma_\perp}[\alpha_A(z) - \alpha_B(z)], \qquad \xi(z) = \frac{i}{2\mathcal{E}_0}\frac{2\pi n P_{B,\mathrm{eff}}}{\epsilon_0 \lambda_{51}}\rho_{51}^{(p)}(z), \qquad P_{B,\mathrm{eff}} = P_B\cos\theta.$$

**Mean-field consistency with semiclassical Maxwell–Bloch Eq. (5)**:
$$\frac{d\langle \hat{a}\rangle}{dz} = \left[\frac{\alpha_A(z)-\alpha_B(z)}{2} + i\beta_{\mathrm{disp}}(z)\right]\langle \hat{a}\rangle + \xi(z),$$
which reproduces $\partial_z E_s = i\frac{2\pi n P_{B,\mathrm{eff}}}{\epsilon_0 \lambda_{51}}\rho_{51}$ identically for $E_s = 2\mathcal{E}_0 \langle\hat{a}\rangle$ (consistent with $\frac{1}{2}\epsilon_0 |E_s|^2 V = \hbar\omega_{51}|\langle\hat{a}\rangle|^2$).

**Exact Purity-Loss Theorem (Replacing Appendix A Eq. 29)**:
$$\frac{d\mathcal{P}}{dz} = \frac{d}{dz}\mathrm{Tr}(\hat{\rho}_F^2) = -(\alpha_A + \alpha_B)\,\mathrm{Tr}\!\left([\hat{\rho}_F, \hat{a}][\hat{a}^\dagger, \hat{\rho}_F]\right) - (\alpha_A - \alpha_B)\,\mathcal{P}.$$
For any initial coherent state $|\alpha\rangle$ ($\mathcal{P}=1$, $\mathrm{Tr}|[\rho_F, \hat{a}]|^2 = 1$), $\left.\frac{d\mathcal{P}}{dz}\right|_{z=0} = -2\alpha_A(0) < 0$ whenever $\rho_{55} > 0$—proving rigorously that genuine purity loss arises from **both** light–matter entanglement (spontaneous emission $\alpha_A$, even for a pure inverted medium) **and** medium mixedness ($\alpha_B > 0$ increases $n_{\mathrm{sp}}$ at fixed net gain).

#### 2.2 Exact $s$-Ordered Fokker–Planck Equation ($P, W, Q$)
For the Cahill–Glauber $s$-ordered quasiprobability distribution $W(\alpha,\alpha^*; s)$ ($s=+1$: Glauber–Sudarshan $P$; $s=0$: Wigner $W$; $s=-1$: Husimi $Q$), the GKSL master equation maps **exactly** to the Fokker–Planck PDE:
$$\frac{\partial W(\alpha,\alpha^*; s)}{\partial z} = \left\{ -\frac{\partial}{\partial\alpha}\!\left[\left(\frac{g_0(z)}{2}+i\beta_{\mathrm{disp}}(z)\right)\alpha + \xi(z)\right] - \frac{\partial}{\partial\alpha^*}\!\left[\left(\frac{g_0(z)}{2}-i\beta_{\mathrm{disp}}(z)\right)\alpha^* + \xi^*(z)\right] + D_s(z)\frac{\partial^2}{\partial\alpha\partial\alpha^*} \right\} W(\alpha,\alpha^*; s),$$
where $g_0(z) = \alpha_A(z) - \alpha_B(z)$ and $D_s(z) = \frac{1+s}{2}\alpha_A(z) + \frac{1-s}{2}\alpha_B(z)$:
- Glauber–Sudarshan $P$ ($s=+1$): $D_P = \alpha_A$
- Wigner $W$ ($s=0$): $D_W = \frac{1}{2}(\alpha_A + \alpha_B)$
- Husimi $Q$ ($s=-1$): $D_Q = \alpha_B$

In real phase-space coordinates $(x,p) = (\mathrm{Re}\,\alpha, \mathrm{Im}\,\alpha)$, using $\partial_\alpha\partial_{\alpha^*} = \frac{1}{4}(\partial_x^2 + \partial_p^2)$:
$$\frac{\partial W}{\partial z} = -\partial_x\!\left[\left(\frac{g_0}{2}x - \beta_{\mathrm{disp}} p + \mathrm{Re}\,\xi\right)W\right] - \partial_p\!\left[\left(\frac{g_0}{2}p + \beta_{\mathrm{disp}} x + \mathrm{Im}\,\xi\right)W\right] + \frac{D_s(z)}{4}\left(\partial_x^2 + \partial_p^2\right)W.$$

#### 2.3 Phenomenological Gain-Saturation Extension (Comparison with Carmichael Vol. 1, Ch. 7)
When the seed intensity approaches the saturation photon number $n_s$, a truncated second-order gain-saturated Fokker–Planck extension in the spirit of Carmichael (*Statistical Methods in Quantum Optics 1*, Ch. 7) replaces $\alpha_{A,B}, \beta_{\mathrm{disp}}$ with intensity-dependent drift and diffusion coefficients (placed inside $\frac{1}{4}(\partial_x^2 + \partial_p^2)[D_s^{\mathrm{sat}} W]$ to preserve exact normalization):
$$\alpha_{A,B}^{\mathrm{sat}}(z, |\alpha|^2) = \frac{\alpha_{A,B}(z)}{1 + |\alpha|^2 / n_s}, \qquad \beta_{\mathrm{disp}}^{\mathrm{sat}}(z, |\alpha|^2) = \frac{\beta_{\mathrm{disp}}(z)}{1 + |\alpha|^2 / n_s}.$$
Our 2D pseudospectral Fokker–Planck PDE solver handles both the exact linear limit ($n_s \to \infty$) and the saturated laser Fokker–Planck regime seamlessly.

#### 2.4 Exact Analytical Propagator (Arbitrary $z$-Dependent Linear Medium)
Define:
$$G(z) = \exp\!\left(\int_0^z [\alpha_A(z')-\alpha_B(z')]\,dz'\right), \quad \phi_{\mathrm{rot}}(z) = \int_0^z \beta_{\mathrm{disp}}(z')\,dz', \quad \kappa(z) = \sqrt{G(z)}\,e^{+i\phi_{\mathrm{rot}}(z)},$$
$$\alpha_{\mathrm{coh}}(z) = \kappa(z)\int_0^z \frac{\xi(z')}{\kappa(z')}\,dz', \quad N_{\mathrm{add}}(z) = G(z)\int_0^z \frac{\alpha_A(z')}{G(z')}\,dz', \quad \Sigma_s(z) = G(z)\int_0^z \frac{D_s(z')}{G(z')}\,dz'.$$
These obey the exact identities (for arbitrary $z$-dependent $\alpha_A(z),\alpha_B(z)$):
$$\Sigma_0(z) = N_{\mathrm{add}}(z) - \frac{G(z)-1}{2}, \qquad \Sigma_{-1}(z) = N_{\mathrm{add}}(z) - [G(z)-1] \ge 0 \quad (\text{Caves' bound } N_{\mathrm{add}} \ge G-1).$$
For a uniform medium, $N_{\mathrm{add}} = n_{\mathrm{sp}}(G-1)$.

1. **Squeezed coherent state** $|\alpha_0, r\rangle = \hat{D}(\alpha_0)\exp\!\left[\frac{r}{2}(\hat{a}^2 - \hat{a}^{\dagger 2})\right]|0\rangle$:
   Exact output Wigner function is Gaussian with mean $\bar{\alpha}_{\mathrm{out}} = \kappa\alpha_0 + \alpha_{\mathrm{coh}}$ and $(x,p)$ covariance matrix
   $$\mathbf{V}_{\mathrm{out}} = G\,\mathbf{R}(\phi_{\mathrm{rot}})\,\mathrm{diag}\!\left(\frac{1}{4}e^{-2r},\ \frac{1}{4}e^{2r}\right)\mathbf{R}^T(\phi_{\mathrm{rot}}) + \frac{\Sigma_0}{2}\mathbf{I}_2, \qquad \mathcal{P}_{\mathrm{out}} = \frac{1}{4\sqrt{\det \mathbf{V}_{\mathrm{out}}}}.$$
   Squeezing survives ($\min_\theta\langle\Delta\hat{X}_\theta^2\rangle < 1/4$) iff
   $$G e^{-2r} + 2\Sigma_0 < 1 \iff G < 1 + \frac{1 - e^{-2r}}{2n_{\mathrm{sp}} - 1 + e^{-2r}} \le 1 + \frac{1}{2n_{\mathrm{sp}}-1}.$$

2. **Even Schrödinger cat state** $|\psi_{\mathrm{cat}}\rangle = \mathcal{N}(|\gamma\rangle + |-\gamma\rangle)$ ($\gamma \in \mathbb{R}$, $\mathcal{N}^2 = [2(1+e^{-2\gamma^2})]^{-1}$):
   Exact output Wigner function (with $\eta = \frac{1}{2} + N_{\mathrm{add}}$, $\tilde{\alpha} = \alpha - \alpha_{\mathrm{coh}}$, $\bar{\gamma} = \kappa\gamma$):
   $$W_{\mathrm{out}}^{\mathrm{cat}}(\alpha) = \frac{\mathcal{N}^2}{\pi \eta}\left\{ e^{-\frac{|\tilde{\alpha}-\bar{\gamma}|^2}{\eta}} + e^{-\frac{|\tilde{\alpha}+\bar{\gamma}|^2}{\eta}} + 2\exp\!\left[-2\gamma^2\frac{2\Sigma_0}{1+2N_{\mathrm{add}}}\right] e^{-\frac{|\tilde{\alpha}|^2}{\eta}} \cos\!\left(\frac{2\sqrt{G}\gamma}{\eta}\,\mathrm{Im}\!\left(e^{-i\phi_{\mathrm{rot}}}\tilde{\alpha}\right)\right) \right\}.$$
   The fringe-visibility decay factor $\exp\!\left[-2\gamma^2\frac{(2n_{\mathrm{sp}}-1)(G-1)}{1+2n_{\mathrm{sp}}(G-1)}\right]$ directly exposes the excess decoherence caused by $n_{\mathrm{sp}} > 1$ compared to an ideal quantum-limited amplifier ($n_{\mathrm{sp}}=1$).

#### 2.5 Exact Operational Photon-Number vs. Optical-Phase Scaling Law
For a large-amplitude coherent input $|\alpha_0\rangle$ ($|\alpha_0| \gg 1$), the exact Fokker–Planck model yields closed-form scaling laws distinguishing ideal quantum-limited amplification ($n_{\mathrm{sp}}=1$) from partially inverted $\mathrm{N}_2^+$ air lasing ($n_{\mathrm{sp}} > 1$):
$$\frac{\Delta n}{\langle n\rangle} \simeq \frac{1}{|\alpha_0|}\sqrt{\frac{1 + 2 n_{\mathrm{sp}}(G-1)}{G}} \xrightarrow{G\gg 1} \frac{\sqrt{2 n_{\mathrm{sp}}}}{|\alpha_0|}, \qquad \Delta\phi_Q \simeq \frac{1}{\sqrt{2}|\alpha_0|}\sqrt{\frac{1 + n_{\mathrm{sp}}(G-1)}{G}} \xrightarrow{G\gg 1} \frac{\sqrt{n_{\mathrm{sp}}}}{\sqrt{2}|\alpha_0|}.$$
- **Ideal quantum-limited PIA ($n_{\mathrm{sp}}=1$, $\alpha_B = 0$)**: Because $D_Q = \alpha_B = 0$, the heterodyne (Husimi-$Q$) phase uncertainty $\Delta\phi_Q = \frac{1}{\sqrt{2}|\alpha_0|}$ is **strictly invariant with gain $G$**, while $\Delta n/\langle n\rangle$ rises by $\sqrt{2}$ (and absolute photon-number uncertainty $\Delta n \propto G|\alpha_0|$ grows linearly with $G$).
- **Partially inverted $\mathrm{N}_2^+$ air laser ($n_{\mathrm{sp}} > 1$, $\alpha_B > 0$)**: Ground-state absorption $\alpha_B > 0$ introduces nonzero $Q$-diffusion $D_Q = \alpha_B$, increasing $\Delta\phi_Q$ by $\sqrt{n_{\mathrm{sp}}}$ and multiplying $Q_M \simeq 2 n_{\mathrm{sp}}(G-1)$ by $n_{\mathrm{sp}}$ relative to the matched-gain ideal amplifier.

