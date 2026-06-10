
"""
Replication of ATM sensitivity & range figure (Fig. 4 in paper).
Uses the notebook's pure-AM fall pulse (no FM chirp) with the fast SU(2) propagator.

Figure 1: Paper replication
  (a) S vs Ω̇(τ_T) for multiple τ_f, with insets (i) and (ii)
  (b) Δ_range vs ω_D^max

Figure 2: Parameter variability — do the constants (0.85, 0.41, 0.9) change with
  rise_len, rise_grad_fraction, and amp_max (A)?
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from ATMPulse_both import ATMPulse

# ─────────────────────────────────────────────────────────────
# Pulse generation (replicates notebook's generatePulseData)
# Pure tangent AM fall, no frequency modulation.
# A   = max amplitude (MHz)
# ang = curvature control parameter (notebook's "ang")
# L   = fall length (µs)
# dt  = timestep (µs)
# Returns: time, complex pulse, Ω̇(τ_T) = ang * b
# ─────────────────────────────────────────────────────────────
def generatePulse(A, ang, L, dt):
    t = np.arange(0, L, dt)
    b = np.arctan(A / ang) / L
    amp = -ang * np.tan(b * (t - L))
    phase = np.zeros_like(t)      # freq = 0 throughout
    pulse = amp * np.exp(-2j * np.pi * phase)
    return t, pulse, float(ang * b)   # Ω̇(τ_T)

# ─────────────────────────────────────────────────────────────
# Fast SU(2) propagator — vectorised over detunings
# ─────────────────────────────────────────────────────────────
def fast_evolve(pulse, dt, det_arr):
    D = len(det_arr)
    psi = np.zeros((D, 2), dtype=complex)
    psi[:, 1] = 1.0           # start in |down>
    for i in range(len(pulse)):
        Rx = np.real(pulse[i])
        Ry = np.imag(pulse[i])
        hx  = -np.pi * (-Rx) * dt
        hy  = -np.pi * ( Ry) * dt
        hz  = -np.pi * det_arr * dt
        mag = np.sqrt(hx**2 + hy**2 + hz**2)
        cm  = np.cos(mag)
        sm  = np.where(mag > 1e-12, np.sin(mag) / mag, 1.0)
        a, b = psi[:, 0].copy(), psi[:, 1].copy()
        psi[:, 0] = (cm - 1j*sm*hz)*a + (-1j*sm*(hx - 1j*hy))*b
        psi[:, 1] = (-1j*sm*(hx + 1j*hy))*a + (cm + 1j*sm*hz)*b
    return np.abs(psi[:, 0])**2

def sensitivity_MHz(prob, det_arr):
    """S = 1/max|dP/dΔ|  (MHz), matching paper's convention."""
    return 1.0 / float(np.max(np.abs(np.gradient(prob, det_arr))))

def fit_zero_intercept(x, y):
    good = ~np.isnan(x) & ~np.isnan(y) & (x > 0) & (y > 0)
    if good.sum() < 2:
        return np.nan
    return float(np.sum(x[good] * y[good]) / np.sum(x[good]**2))

# ─────────────────────────────────────────────────────────────
# Detuning array — wide + fine resolution (matches notebook)
# ─────────────────────────────────────────────────────────────
DET_LO  = np.arange(-1.0, -0.005, 0.05)
DET_HI  = np.arange(-0.005, 0.005, 0.0005)
DET_ARR = np.concatenate([DET_LO, DET_HI, -DET_LO[::-1]])
DT      = 0.1     # µs  (matches notebook)

# ─────────────────────────────────────────────────────────────
# Baseline parameters (A=10 MHz, notebook Cell 12)
# ─────────────────────────────────────────────────────────────
BASE_A    = 10.0    # max amplitude (MHz)
TAU_F_VALS = np.logspace(np.log10(10), np.log10(1000), 7)   # µs
N_GRAD    = 25

# ════════════════════════════════════════════════════════════
# SECTION 1 — Baseline sweep
# ════════════════════════════════════════════════════════════
print("=== Section 1: Baseline S vs Ω̇(τ_T) ===")

sens_mat = np.full((len(TAU_F_VALS), N_GRAD), np.nan)
grad_mat = np.full((len(TAU_F_VALS), N_GRAD), np.nan)

for i, tf in enumerate(TAU_F_VALS):
    # ang range: logspace matching notebook's pGradArray
    # scale: ang_min such that Ω̇(τ_T) = ang*b ≈ 0.005/tf²·BASE_A
    # approximate: b≈arctan(A/ang)/L → for large A/ang: b≈π/(2L) → Ω̇≈ang·π/(2L)
    # so ang_min ≈ 0.005·BASE_A/tf, ang_max ≈ BASE_A*5
    ang_arr = np.logspace(
        np.log10(max(1e-4, BASE_A * 0.003 / tf)),
        np.log10(BASE_A * 3),
        N_GRAD
    )
    for j, ang in enumerate(ang_arr):
        try:
            _, pulse, gdot = generatePulse(BASE_A, ang, tf, DT)
            prob = fast_evolve(pulse, DT, DET_ARR)
            sens_mat[i, j] = sensitivity_MHz(prob, DET_ARR)
            grad_mat[i, j] = abs(gdot)
        except Exception:
            pass

    n_ok = np.sum(~np.isnan(sens_mat[i]))
    print(f"  τ_f={tf:7.1f} µs  {n_ok}/{N_GRAD} valid  "
          f"grad=[{np.nanmin(grad_mat[i]):.2e}, {np.nanmax(grad_mat[i]):.2e}]  "
          f"S=[{np.nanmin(sens_mat[i]):.4f}, {np.nanmax(sens_mat[i]):.4f}]")

# ── Range sweep using ATMPulse with FM chirp ─────────────────
print("\n=== Section 1b: Δ_range vs ω_D^max ===")
FREQ_VALS = np.logspace(0, 2, 14)
range_arr = np.zeros(len(FREQ_VALS))
RISE_LEN_R = 5.0; FALL_LEN_R = 20.0

for k, fm in enumerate(FREQ_VALS):
    hw = fm * 2.2
    da = np.concatenate([
        np.arange(-hw,   -fm*0.02, fm*0.05),
        np.arange(-fm*0.02, fm*0.02, fm*0.001),
        np.arange( fm*0.02, hw,     fm*0.05)
    ])
    try:
        p = ATMPulse(RISE_LEN_R + FALL_LEN_R, RISE_LEN_R, FALL_LEN_R,
                     1.0, fm, 0.5, 0.5, np.tan, np.tan)
        dt_p = p.dt
        prob  = fast_evolve(p.pulseDataRightReal + 1j*p.pulseDataRightImag,
                            dt_p, da)
        high  = np.where(prob > 0.99)[0]
        range_arr[k] = 2.0 * abs(da[high[0]]) if len(high) else np.nan
    except Exception:
        range_arr[k] = np.nan
    print(f"  ω_D^max={fm:6.1f} MHz  →  Δ_range={range_arr[k]:.3f} MHz")

# ── Baseline fits ─────────────────────────────────────────────
def derive_mins(tf_arr, sm, gm):
    min_S   = np.full(len(tf_arr), np.nan)
    min_idx = np.zeros(len(tf_arr), dtype=int)
    for i in range(len(tf_arr)):
        row = sm[i]; valid = ~np.isnan(row)
        if valid.sum() == 0: continue
        mi = np.nanargmin(row)
        min_S[i] = row[mi]; min_idx[i] = mi
    a_s = fit_zero_intercept(1.0 / tf_arr, min_S)
    gam = np.array([abs(gm[i, min_idx[i]])
                    if not np.isnan(gm[i, min_idx[i]]) else np.nan
                    for i in range(len(tf_arr))])
    a_g = fit_zero_intercept(1.0 / tf_arr**2, gam)
    return a_s, a_g, min_S, min_idx, gam

a_smin_b, a_gmin_b, min_S_b, min_idx_b, gam_b = \
    derive_mins(TAU_F_VALS, sens_mat, grad_mat)
print(f"\nBaseline  a={a_smin_b:.3f} (paper 0.85)  b={a_gmin_b:.4f} (paper 0.41)")

# ════════════════════════════════════════════════════════════
# SECTION 2 — Parameter variability  (vary A, run_len doesn't
# apply here since there's no rise in this pure-fall pulse,
# but we reproduce the concept by varying A and dt)
# ════════════════════════════════════════════════════════════
print("\n=== Section 2: Parameter variability (A values) ===")

A_VALS   = [5.0, 10.0, 20.0]     # max amplitude
TAU_F_V  = np.logspace(np.log10(10), np.log10(1000), 7)
N_GRAD_V = 18

# Also vary the ATMPulse rise params for the FM-based comparison
RISE_LENS  = [2.0, 5.0, 15.0]
RISE_GRADS = [0.2, 0.5, 0.8]

variant_res = {}    # key → (a_smin, a_gmin, sm, gm)

# ── Vary A ───────────────────────────────────────────────────
for A in A_VALS:
    sm_v = np.full((len(TAU_F_V), N_GRAD_V), np.nan)
    gm_v = np.full((len(TAU_F_V), N_GRAD_V), np.nan)
    for i, tf in enumerate(TAU_F_V):
        ang_arr = np.logspace(
            np.log10(max(1e-4, A * 0.003 / tf)),
            np.log10(A * 3),
            N_GRAD_V
        )
        for j, ang in enumerate(ang_arr):
            try:
                _, pulse, gdot = generatePulse(A, ang, tf, DT)
                prob = fast_evolve(pulse, DT, DET_ARR)
                sm_v[i, j] = sensitivity_MHz(prob, DET_ARR)
                gm_v[i, j] = abs(gdot)
            except Exception:
                pass
    a_s, a_g, *_ = derive_mins(TAU_F_V, sm_v, gm_v)
    variant_res[('amp_max', A)] = (a_s, a_g, sm_v, gm_v)
    print(f"  A={A:.1f}  →  a={a_s:.3f}  b={a_g:.4f}")

# ── Vary rise_len (ATMPulse with FM) ─────────────────────────
print("\n  Varying rise_len (ATMPulse):")
DET_ATM = DET_ARR   # reuse same detuning array
for rl in RISE_LENS:
    sm_v = np.full((len(TAU_F_V), N_GRAD_V), np.nan)
    gm_v = np.full((len(TAU_F_V), N_GRAD_V), np.nan)
    for i, tf in enumerate(TAU_F_V):
        # sweep fall_grad_frac
        gf_arr = np.logspace(
            np.log10(max(1e-4, 0.003 / tf)),
            np.log10(min(3.0, 3.0)),
            N_GRAD_V
        )
        for j, gf in enumerate(gf_arr):
            try:
                p = ATMPulse(rl + tf, rl, tf, 1.0, 0.6, 0.5, gf, np.tan, np.tan)
                prob = fast_evolve(
                    p.pulseDataRightReal + 1j*p.pulseDataRightImag,
                    p.dt, DET_ATM
                )
                sm_v[i, j] = sensitivity_MHz(prob, DET_ATM)
                gm_v[i, j] = abs(p.fallGrad)
            except Exception:
                pass
    a_s, a_g, *_ = derive_mins(TAU_F_V, sm_v, gm_v)
    variant_res[('rise_len', rl)] = (a_s, a_g, sm_v, gm_v)
    print(f"  rise_len={rl:.1f}  →  a={a_s:.3f}  b={a_g:.4f}")

# ── Vary rise_grad (ATMPulse with FM) ────────────────────────
print("\n  Varying rise_grad:")
for rg in RISE_GRADS:
    sm_v = np.full((len(TAU_F_V), N_GRAD_V), np.nan)
    gm_v = np.full((len(TAU_F_V), N_GRAD_V), np.nan)
    for i, tf in enumerate(TAU_F_V):
        gf_arr = np.logspace(
            np.log10(max(1e-4, 0.003 / tf)),
            np.log10(3.0),
            N_GRAD_V
        )
        for j, gf in enumerate(gf_arr):
            try:
                p = ATMPulse(5.0 + tf, 5.0, tf, 1.0, 0.6, rg, gf, np.tan, np.tan)
                prob = fast_evolve(
                    p.pulseDataRightReal + 1j*p.pulseDataRightImag,
                    p.dt, DET_ATM
                )
                sm_v[i, j] = sensitivity_MHz(prob, DET_ATM)
                gm_v[i, j] = abs(p.fallGrad)
            except Exception:
                pass
    a_s, a_g, *_ = derive_mins(TAU_F_V, sm_v, gm_v)
    variant_res[('rise_grad', rg)] = (a_s, a_g, sm_v, gm_v)
    print(f"  rise_grad={rg:.2f}  →  a={a_s:.3f}  b={a_g:.4f}")

print("\nAll sims done. Plotting …")

# ════════════════════════════════════════════════════════════
# FIGURE 1 — Paper replication
# ════════════════════════════════════════════════════════════
COLORS_TF = plt.cm.tab10(np.linspace(0, 0.85, len(TAU_F_VALS)))

fig1 = plt.figure(figsize=(10, 10))
gs1  = gridspec.GridSpec(2, 1, figure=fig1,
                         height_ratios=[3, 1.6], hspace=0.38,
                         left=0.12, right=0.97, top=0.96, bottom=0.08)
ax   = fig1.add_subplot(gs1[0])
axD  = fig1.add_subplot(gs1[1])

# Reference line S = 0.9√Ω̇
x_ref = np.logspace(-7, 0, 300)
ax.plot(x_ref, 0.9 * np.sqrt(x_ref), color='black', ls='-.', lw=1.5, zorder=5,
        label=r'$S = 0.9\sqrt{\dot{\Omega}(\tau_T)}$')

for i, tf in enumerate(TAU_F_VALS):
    row_g = grad_mat[i]; row_s = sens_mat[i]
    valid = ~np.isnan(row_g) & ~np.isnan(row_s)
    if valid.sum() == 0: continue
    ax.plot(row_g[valid], row_s[valid],
            color=COLORS_TF[i], lw=2, alpha=0.8,
            label=rf'$\tau_f = {tf:.1f}\,\mu$s')

ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel(r'$\dot{\Omega}(\tau_T)$ (MHz$^2$)', fontsize=15)
ax.set_ylabel('Sensitivity (MHz)', fontsize=15)
ax.set_title('(a)', fontsize=15, fontweight='bold', loc='left')
ax.set_ylim(5e-4, 5e1)
ax.legend(fontsize=11, loc='lower right', frameon=True, ncol=2)
ax.grid(True, which='both', ls=':', lw=0.7, color='#cccccc')

# ── Inset (i): S_min vs 1/τ_f ────────────────────────────────
axins1 = inset_axes(ax, width=2.8, height=1.45, loc='upper left',
                    bbox_to_anchor=(0.03, 0.97), bbox_transform=ax.transAxes)
x_i  = 1.0 / TAU_F_VALS
good = ~np.isnan(min_S_b)
axins1.scatter(x_i[good], min_S_b[good], marker='x', color='grey', s=30, zorder=3)
if good.sum() >= 2:
    xf = np.logspace(np.log10(x_i[good].min()), np.log10(x_i[good].max()), 200)
    axins1.plot(xf, a_smin_b * xf, lw=2, color='k',
                label=rf'$S_{{\min}}\approx\frac{{{a_smin_b:.2f}}}{{\tau_f}}$')
axins1.set_xscale('log'); axins1.set_yscale('log')
axins1.set_xlabel(r'$1/\tau_f$ (MHz)', fontsize=11)
axins1.set_ylabel(r'$S_{\min}$ (MHz)', fontsize=11)
axins1.tick_params(labelsize=8)
axins1.legend(fontsize=11)
axins1.set_title('(i)', fontsize=13, fontweight='bold', loc='left')
axins1.grid(True, which='both', ls=':', lw=0.6, color='#cccccc')

# ── Inset (ii): Ω̇|_S_min vs 1/τ_f² ──────────────────────────
axins2 = inset_axes(ax, width=2.8, height=1.45, loc='upper left',
                    bbox_to_anchor=(0.48, 0.97), bbox_transform=ax.transAxes)
x_ii = 1.0 / TAU_F_VALS**2
good2 = ~np.isnan(gam_b)
axins2.scatter(x_ii[good2], gam_b[good2], marker='x', color='grey', s=30, zorder=3)
if good2.sum() >= 2:
    xf2 = np.logspace(np.log10(x_ii[good2].min()), np.log10(x_ii[good2].max()), 200)
    axins2.plot(xf2, a_gmin_b * xf2, lw=2, color='k',
                label=rf'$\dot{{\Omega}}(\tau_T)$ for $S_{{\min}}\approx\frac{{{a_gmin_b:.2f}}}{{\tau_f^2}}$')
axins2.set_xscale('log'); axins2.set_yscale('log')
axins2.set_xlabel(r'$1/\tau_f^2$ (MHz$^2$)', fontsize=11)
axins2.set_ylabel(r'$\dot{\Omega}(\tau_T)$ (MHz$^2$)', fontsize=11)
axins2.tick_params(labelsize=8)
axins2.legend(fontsize=9)
axins2.set_title('(ii)', fontsize=13, fontweight='bold', loc='left')
axins2.grid(True, which='both', ls=':', lw=0.6, color='#cccccc')

# ── Panel (b): Δ_range vs ω_D^max ────────────────────────────
valid_r = range_arr > 0
if valid_r.sum() > 1:
    axD.plot(FREQ_VALS[valid_r], FREQ_VALS[valid_r],
             color='#b03060', lw=1.2, ls='--', alpha=0.35)
    axD.plot(FREQ_VALS[valid_r], range_arr[valid_r],
             color='#b03060', lw=2,
             label=r'$\Delta_{\rm range}\approx\omega_D^{\rm max}$')
    axD.scatter(FREQ_VALS[valid_r], range_arr[valid_r],
                marker='x', color='#b03060', s=45, zorder=4)
axD.set_xscale('log'); axD.set_yscale('log')
axD.set_xlabel(r'$\omega_D^{\rm max}$ (MHz)', fontsize=15)
axD.set_ylabel(r'$\Delta_{\rm range}$ (MHz)', fontsize=15)
axD.set_title('(b)', fontsize=15, fontweight='bold', loc='left')
axD.legend(fontsize=12)
axD.grid(True, which='both', ls=':', lw=0.7, color='#cccccc')

fig1.suptitle(
    rf'ATM Sensitivity & Range Scaling  ($A = {BASE_A:.0f}$ MHz,  '
    rf'pure-AM fall pulse,  $dt = {DT}\ \mu$s)',
    fontsize=12, y=0.995
)
out1 = './ATM_Sensitivity_Replication.png'
fig1.savefig(out1, dpi=180, bbox_inches='tight', facecolor='white')
print(f"Saved → {out1}")
plt.close(fig1)

# ════════════════════════════════════════════════════════════
# FIGURE 2 — Parameter variability: do a, b change?
# ════════════════════════════════════════════════════════════
PANEL_GROUPS = [
    ('amp_max',   A_VALS,      r'$A$ (Ω_max, MHz)',          ['#1f77b4','#ff7f0e','#2ca02c']),
    ('rise_len',  RISE_LENS,   r'$\tau_r$ (µs)',              ['#9467bd','#8c564b','#e377c2']),
    ('rise_grad', RISE_GRADS,  r'$\dot{\Omega}(0)$ fraction', ['#d62728','#17becf','#555555']),
]

fig2 = plt.figure(figsize=(16, 14))
gs2  = gridspec.GridSpec(3, 3, figure=fig2, hspace=0.55, wspace=0.32,
                         left=0.08, right=0.97, top=0.93, bottom=0.07)

# Column headers
col_titles = [
    r'$S$ vs $\dot{\Omega}(\tau_T)$ — multiple $\tau_f$',
    r'Fitted $a$ in $S_{\min} \approx a/\tau_f$',
    r'Fitted $b$ in $\dot{\Omega}|_{S_{\min}} \approx b/\tau_f^2$',
]
for ci, ct in enumerate(col_titles):
    fig2.text(0.09 + ci * 0.305, 0.955, ct,
              ha='left', va='bottom', fontsize=11.5, fontweight='bold',
              color='#333333')

for row_i, (param_key, param_vals, xlabel, pcols) in enumerate(PANEL_GROUPS):
    a_smins = [variant_res[(param_key, pv)][0] for pv in param_vals]
    a_gmins = [variant_res[(param_key, pv)][1] for pv in param_vals]

    # ── col 0: S vs Ω̇ for middle parameter value ─────────────
    ax0 = fig2.add_subplot(gs2[row_i, 0])
    pv_mid = param_vals[1]
    _, _, sm_mid, gm_mid = variant_res[(param_key, pv_mid)]

    x_ref2 = np.logspace(-7, 0, 200)
    ax0.plot(x_ref2, 0.9*np.sqrt(x_ref2), 'k-.', lw=1.2, zorder=5,
             label=r'$0.9\sqrt{\dot\Omega}$')
    for i, tf in enumerate(TAU_F_V):
        rg_ = gm_mid[i]; rs_ = sm_mid[i]
        valid = ~np.isnan(rg_) & ~np.isnan(rs_)
        if valid.sum() == 0: continue
        ax0.plot(rg_[valid], rs_[valid], color=COLORS_TF[i],
                 lw=1.5, alpha=0.8, label=rf'$\tau_f={tf:.0f}$')
    ax0.set_xscale('log'); ax0.set_yscale('log')
    ax0.set_xlabel(r'$\dot{\Omega}(\tau_T)$ (MHz²)', fontsize=11)
    ax0.set_ylabel('$S$ (MHz)', fontsize=11)
    ax0.set_title(rf'{xlabel} = {pv_mid}', fontsize=10)
    ax0.legend(fontsize=7, loc='lower right', ncol=2)
    ax0.grid(True, which='both', ls=':', lw=0.6, color='#cccccc')
    ax0.set_ylim(5e-4, 5e1)

    # ── col 1: fitted a vs parameter ─────────────────────────
    ax1 = fig2.add_subplot(gs2[row_i, 1])
    for xp, yp, c in zip(param_vals, a_smins, pcols):
        ax1.scatter(xp, yp, color=c, s=90, zorder=4)
        ax1.annotate(f'{yp:.3f}', (xp, yp), textcoords='offset points',
                     xytext=(5, 5), fontsize=9, color=c)
    ax1.plot(param_vals, a_smins, color='grey', lw=1.2, ls='--')
    ax1.axhline(0.85, color='black', ls=':', lw=1.5, alpha=0.7,
                label='paper: 0.85')
    ax1.axhline(a_smin_b, color='navy', ls='--', lw=1, alpha=0.5,
                label=f'baseline: {a_smin_b:.2f}')
    ax1.set_xlabel(xlabel, fontsize=11)
    ax1.set_ylabel(r'$a$  (MHz·µs)', fontsize=11)
    ax1.grid(True, ls=':', lw=0.6, color='#cccccc')
    ax1.legend(fontsize=9)

    # ── col 2: fitted b vs parameter ─────────────────────────
    ax2_ = fig2.add_subplot(gs2[row_i, 2])
    for xp, yp, c in zip(param_vals, a_gmins, pcols):
        ax2_.scatter(xp, yp, color=c, s=90, zorder=4)
        ax2_.annotate(f'{yp:.4f}', (xp, yp), textcoords='offset points',
                      xytext=(5, 5), fontsize=9, color=c)
    ax2_.plot(param_vals, a_gmins, color='grey', lw=1.2, ls='--')
    ax2_.axhline(0.41, color='black', ls=':', lw=1.5, alpha=0.7,
                 label='paper: 0.41')
    ax2_.axhline(a_gmin_b, color='navy', ls='--', lw=1, alpha=0.5,
                 label=f'baseline: {a_gmin_b:.4f}')
    ax2_.set_xlabel(xlabel, fontsize=11)
    ax2_.set_ylabel(r'$b$  (MHz²·µs²)', fontsize=11)
    ax2_.grid(True, ls=':', lw=0.6, color='#cccccc')
    ax2_.legend(fontsize=9)

fig2.suptitle(
    r'Sensitivity Scaling Constants vs $A$ (Ω_max), $\tau_r$, $\dot{\Omega}(0)$ fraction'
    '\n'
    r'Pure-AM fall baseline  ($a_{\rm paper}=0.85$,  $b_{\rm paper}=0.41$,  '
    r'$S\propto 0.9\sqrt{\dot{\Omega}}$)',
    fontsize=13, fontweight='bold', y=0.975
)

out2 = './ATM_Sensitivity_Parameter_Variability.png'
fig2.savefig(out2, dpi=160, bbox_inches='tight', facecolor='white')
print(f"Saved → {out2}")
plt.close(fig2)

# ── Summary table ─────────────────────────────────────────────
print("\n=== Fitted constants summary ===")
print(f"{'Parameter':30s}  {'a  (paper 0.85)':>18}  {'b  (paper 0.41)':>18}")
print(f"{'Baseline (A=10, pure-AM)':30s}  {a_smin_b:>18.3f}  {a_gmin_b:>18.4f}")
for param_key, param_vals, xlabel, _ in PANEL_GROUPS:
    for pv in param_vals:
        a_s, a_g = variant_res[(param_key, pv)][:2]
        label = f"  {param_key}={pv:.2f}"
        print(f"{label:30s}  {a_s:>18.3f}  {a_g:>18.4f}")