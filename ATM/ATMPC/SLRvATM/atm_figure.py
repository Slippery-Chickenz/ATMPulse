"""
ATM Pulse – Parameter Dependence Figure
========================================

METRIC DEFINITIONS
------------------
Sensitivity  S = max_Δ |dP/dΔ|               [MHz⁻¹]
  The steepest gradient anywhere on the response curve.
  Higher S → sharper detuning discrimination.

Ripple       R = (P_max − P_min) / P_mean    [dimensionless, on plateau P > 0.75]
  Peak-to-peak oscillation on the excited plateau normalised by the
  plateau mean.  Lower R → flatter, more binary plateau.

Range        Δ_range = span{Δ : P > 0.85·P_plateau_mean}
  Width of the excited detuning window at 85% of the plateau mean.
  Mirrors the −3 dB bandwidth concept referenced to the pulse's own
  plateau rather than to unity, so it is always well-defined.

VARIABLE ROLES (empirical)
---------------------------
dOt_fall  → PRIMARY control of S (S ∝ 1/dOt_fall at small values)
fallLen   → secondary S control via minimum achievable sensitivity
freqMax   → PRIMARY control of Δ_range (Δ_range ≈ freqMax, linear)
ampMax    → adiabaticity scale; affects R when too small
midLen    → Δ_range fine-tuning (longer chirp → slightly wider range)
riseLen   → R fine-tuning (longer adiabatic entry → lower R)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import LogLocator, NullFormatter
from scipy.optimize import root_scalar

# ─── Pulse construction ────────────────────────────────────────────
def _solve_beta(Amax, d0, L):
    """Solve β: (d0/β)·tan(βL) = Amax  (paper Eq. 4 boundary condition)"""
    def eq(b): return np.tan(b * L) - Amax * b / d0
    lo, hi = 1e-9, np.pi / (2 * L) - 1e-9
    try:
        if eq(lo) * eq(hi) >= 0:
            return None
        sol = root_scalar(eq, bracket=(lo, hi), method='brentq')
        return sol.root if sol.converged else None
    except Exception:
        return None


def build_atm(riseLen, midLen, fallLen, ampMax, freqMax,
              dOt_rise, dOt_fall, dt=0.001):
    """
    Build ATM pulse Rx, Ry arrays (paper Eqs. 4–6).

    Parameters (all in MHz / µs)
    ─────────────────────────────
    riseLen   τr  – rise segment duration
    midLen    τc  – constant / chirp duration
    fallLen   τf  – fall segment duration
    ampMax    Ωmax – peak Rabi frequency
    freqMax   ωD^max – maximum drive frequency offset
    dOt_rise  Ω̇(0)   – initial rise gradient  (implicit, unnormalised)
    dOt_fall  Ω̇(τT)  – final fall gradient    (primary sensitivity knob)
    """
    τr, τc, τf = riseLen, midLen, fallLen
    t_r = np.arange(0, τr, dt)
    t_m = np.arange(0, τc, dt)
    t_f = np.arange(0, τf + dt / 2, dt)
    t_f = t_f[t_f <= τf + 1e-9]

    # Rise amplitude: Ω(t) = (Ω̇(0)/βr)·tan(βr·t)
    βr = _solve_beta(ampMax, dOt_rise, τr)
    amp_r = (dOt_rise / βr) * np.tan(βr * t_r) if βr else ampMax * t_r / τr

    # Constant amplitude
    amp_m = np.full(len(t_m), ampMax)

    # Fall amplitude: Ω(t) = −(Ω̇(τT)/βf)·tan(βf·(t−τT))
    βf = _solve_beta(ampMax, dOt_fall, τf)
    amp_f = (-(dOt_fall / βf) * np.tan(βf * (t_f - τf))
             if βf else ampMax * (1 - t_f / τf))

    amp = np.concatenate([amp_r, amp_m, amp_f])
    nR, nM = len(amp_r), len(amp_m)
    N = len(amp)

    # Drive frequency: ωD^max (rise) → linear chirp to 0 (mid) → 0 (fall)
    freq = np.zeros(N)
    freq[:nR] = freqMax
    if nM > 0:
        freq[nR:nR + nM] = freqMax * (1 - np.arange(nM) / nM)

    # Phase accumulation: ϕD(t) = ∫₀ᵗ ωD dτ
    phase = np.cumsum(freq) * dt
    Rx = amp * np.cos(2 * np.pi * phase)
    Ry = -amp * np.sin(2 * np.pi * phase)
    return Rx, Ry, dt


# ─── State evolution ───────────────────────────────────────────────
def evolve(Rx, Ry, det_arr, dt):
    """
    Vectorised exact SU(2) evolution over all detunings simultaneously.
    Initial state |↓⟩.  Returns P(↑|ψ(τT, Δ)).
    """
    D = len(det_arr)
    psi = np.zeros((D, 2), dtype=complex)
    psi[:, 1] = 1.0                      # |↓⟩

    for i in range(len(Rx)):
        hx  = -np.pi * (-Rx[i]) * dt
        hy  = -np.pi * ( Ry[i]) * dt
        hz  = -np.pi * det_arr   * dt
        mag = np.sqrt(hx**2 + hy**2 + hz**2)
        cm  = np.cos(mag)
        sm  = np.where(mag > 1e-12, np.sin(mag) / mag, 1.0)
        a, b_ = psi[:, 0].copy(), psi[:, 1].copy()
        psi[:, 0] = (cm - 1j*sm*hz)*a + (-1j*sm*(hx - 1j*hy))*b_
        psi[:, 1] = (-1j*sm*(hx + 1j*hy))*a + (cm + 1j*sm*hz)*b_

    return np.abs(psi[:, 0])**2


# ─── Metric extraction ─────────────────────────────────────────────
def compute_metrics(P, det, pl_thr=0.75, rng_frac=0.85):
    """
    S        = max |dP/dΔ|
    Ripple R = (P_max − P_min) / P_mean  on plateau {P > pl_thr}
    Range    = width of largest contiguous block where P > rng_frac·P_plateau_mean
    """
    dP = np.gradient(P, det)
    S  = float(np.max(np.abs(dP)))

    mask = P > pl_thr
    if mask.sum() < 5:
        return S, np.nan, np.nan

    P_pl = P[mask]
    pm   = P_pl.mean()
    R    = float((P_pl.max() - P_pl.min()) / pm)

    thr   = rng_frac * pm
    above = P > thr
    idx   = np.where(above)[0]
    if len(idx) < 2:
        return S, R, np.nan

    diffs = np.diff(idx)
    gaps  = np.where(diffs > 8)[0]
    segs  = np.split(idx, gaps + 1)
    block = max(segs, key=len)
    rng   = float(abs(det[block[-1]] - det[block[0]]))
    return S, R, rng


# ─── Convenience runner ────────────────────────────────────────────
_BASE = dict(riseLen=5, midLen=15, fallLen=15, ampMax=1.0,
             freqMax=1.0, dOt_rise=0.15, dOt_fall=0.01)

def _det(fm, n=1200):
    return np.linspace(-fm * 1.3, fm * 0.3, n)

def run_metrics(params):
    fm = params['freqMax']
    det = _det(fm)
    Rx, Ry, dt = build_atm(**params)
    P = evolve(Rx, Ry, det, dt)
    return P, det, *compute_metrics(P, det)


# ══════════════════════════════════════════════════════════════════
# SWEEPS
# ══════════════════════════════════════════════════════════════════
print("Running sweeps …", flush=True)

fg_vals  = np.logspace(-3, -0.5, 16)
ft_vals  = np.linspace(5, 35, 13)
fm_vals  = np.linspace(0.3, 2.5, 14)
am_vals  = np.array([0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0])
mt_vals  = np.linspace(4, 30, 12)
rt_vals  = np.linspace(2, 20, 12)

def sweep(key, vals):
    S_l, R_l, rng_l = [], [], []
    for v in vals:
        _, _, S, R, rng = run_metrics({**_BASE, key: v})
        S_l.append(S); R_l.append(R); rng_l.append(rng)
    return np.array(S_l), np.array(R_l), np.array(rng_l)

fg_S, fg_R, fg_rng = sweep('dOt_fall', fg_vals)
ft_S, ft_R, ft_rng = sweep('fallLen',  ft_vals)
fm_S, fm_R, fm_rng = sweep('freqMax',  fm_vals)
am_S, am_R, am_rng = sweep('ampMax',   am_vals)
mt_S, mt_R, mt_rng = sweep('midLen',   mt_vals)
rt_S, rt_R, rt_rng = sweep('riseLen',  rt_vals)

# 2-D grid: dOt_fall × fallLen
print("2-D grid …", flush=True)
FG2 = np.logspace(-3, -0.5, 12)
FT2 = np.linspace(5, 35, 11)
g_S   = np.full((len(FT2), len(FG2)), np.nan)
g_R   = np.full((len(FT2), len(FG2)), np.nan)
g_rng = np.full((len(FT2), len(FG2)), np.nan)
for i, ft in enumerate(FT2):
    for j, fg in enumerate(FG2):
        _, _, S, R, rng = run_metrics({**_BASE, 'fallLen': ft, 'dOt_fall': fg})
        g_S[i, j] = S; g_R[i, j] = R; g_rng[i, j] = rng

# Representative response curves
print("Representative curves …", flush=True)
rep_curves = {
    'dOt_fall':  ([0.001, 0.005, 0.02, 0.1],  'dOt_fall'),
    'freqMax':   ([0.4, 0.7, 1.0, 1.8],        'freqMax'),
    'ampMax':    ([0.15, 0.3, 0.7, 2.0],        'ampMax'),
    'riseLen':   ([1, 4, 10, 18],               'riseLen'),
}

curves = {}   # key → list of (det, P, label)
for grp, (vals, key) in rep_curves.items():
    curves[grp] = []
    for v in vals:
        p = {**_BASE, key: v}
        fm = p['freqMax']
        det = _det(fm, 800)
        Rx, Ry, dt = build_atm(**p)
        P = evolve(Rx, Ry, det, dt)
        curves[grp].append((det, P, f'{key}={v}'))

print("Done. Building figure …", flush=True)


# ══════════════════════════════════════════════════════════════════
# FIGURE
# ══════════════════════════════════════════════════════════════════
# Two-column paper style: 7 inches wide, tall
FW = 7.2   # inches (two-column ~7")
FH = 10.5

plt.rcParams.update({
    'font.family':     'sans-serif',
    'font.size':        7,
    'axes.titlesize':   7,
    'axes.labelsize':   7,
    'xtick.labelsize':  6,
    'ytick.labelsize':  6,
    'legend.fontsize':  5.5,
    'legend.handlelength': 1.2,
    'legend.handletextpad': 0.4,
    'legend.borderpad':    0.3,
    'legend.labelspacing': 0.25,
    'lines.linewidth':  1.0,
    'axes.linewidth':   0.6,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.major.size':  2.5,
    'ytick.major.size':  2.5,
    'grid.linewidth':   0.4,
    'grid.alpha':       0.4,
})

fig = plt.figure(figsize=(FW, FH))

# ── colour palette ──────────────────────────────────────────────
CS  = '#1565C0'   # sensitivity – navy blue
CR  = '#B71C1C'   # ripple      – deep red
CRG = '#2E7D32'   # range       – forest green

CMAP_S   = 'Blues'
CMAP_R   = 'Reds'
CMAP_RNG = 'Greens'

palettes = {
    'dOt_fall': ['#1a237e','#1976D2','#64B5F6','#B3E5FC'],
    'freqMax':  ['#1B5E20','#388E3C','#81C784','#C8E6C9'],
    'ampMax':   ['#4A148C','#7B1FA2','#CE93D8','#F3E5F5'],
    'riseLen':  ['#E65100','#F57C00','#FFB74D','#FFE0B2'],
}

def sp(ax):
    ax.grid(True, ls='--')
    for s in ax.spines.values():
        s.set_linewidth(0.5)

# ── top-level GridSpec: 4 rows ───────────────────────────────────
outer = gridspec.GridSpec(4, 1, figure=fig,
                          hspace=0.55,
                          top=0.95, bottom=0.04,
                          left=0.08, right=0.97)

# ── Row 0: representative response curves (4 panels) ─────────────
row0 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.42)
groups  = list(rep_curves.keys())
xlabels = ['Detuning Δ (MHz)'] * 4
titles  = [r'Varying $\dot\Omega(\tau_T)$',
           r'Varying $\omega_D^{\rm max}$',
           r'Varying $\Omega_{\rm max}$',
           r'Varying $\tau_r$']

for col, (grp, ttl) in enumerate(zip(groups, titles)):
    ax = fig.add_subplot(row0[col])
    pal = palettes[grp]
    for (det, P, lbl), c in zip(curves[grp], pal):
        # shorten label
        val = lbl.split('=')[1]
        ax.plot(det, P, color=c, lw=0.95, label=val)
    ax.set_xlabel('Δ (MHz)', fontsize=6)
    ax.set_ylabel('P(↑)' if col == 0 else '', fontsize=6)
    ax.set_ylim(-0.05, 1.15)
    ax.set_title(ttl, pad=3)
    ax.legend(title=lbl.split('=')[0], ncol=2, fontsize=5,
              title_fontsize=5, loc='upper left')
    sp(ax)
    if col == 0:
        ax.text(-0.25, 1.13, '(a)', transform=ax.transAxes,
                fontsize=8, fontweight='bold', va='top')

# ── Row 1: 1-D metric sweeps, all 6 variables ────────────────────
row1 = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[1], wspace=0.62)

sweep_spec = [
    (r'$\dot\Omega(\tau_T)$ (MHz/µs)', 'log', fg_vals, fg_S, fg_R, fg_rng,
     r'$\dot\Omega(\tau_T)$'),
    (r'$\tau_f$ (µs)',                 'lin', ft_vals, ft_S, ft_R, ft_rng,
     r'$\tau_f$'),
    (r'$\omega_D^{\rm max}$ (MHz)',    'lin', fm_vals, fm_S, fm_R, fm_rng,
     r'$\omega_D^{\rm max}$'),
    (r'$\Omega_{\rm max}$ (MHz)',      'lin', am_vals, am_S, am_R, am_rng,
     r'$\Omega_{\rm max}$'),
    (r'$\tau_c$ (µs)',                 'lin', mt_vals, mt_S, mt_R, mt_rng,
     r'$\tau_c$'),
    (r'$\tau_r$ (µs)',                 'lin', rt_vals, rt_S, rt_R, rt_rng,
     r'$\tau_r$'),
]

panel_labels = ['(b)','(c)','(d)','(e)','(f)','(g)']
for k, (xlabel, xsc, xs, Sv, Rv, Rv2, varname) in enumerate(sweep_spec):
    ax  = fig.add_subplot(row1[k])
    ax2 = ax.twinx()

    ax.plot(xs, Sv, color=CS, lw=1.1, marker='o', ms=2.2, label='S')
    if xsc == 'log':
        ax.set_xscale('log')
        ax2.set_xscale('log')

    # Ripple on right axis (red dashes)
    ax2.plot(xs, Rv,  color=CR, lw=1.0, ls='--', marker='s', ms=2.0, label='R')
    # Range on right axis (green dash-dot), scaled for visibility
    rng_arr = np.array(Rv2, dtype=float)
    ax2.plot(xs, rng_arr, color=CRG, lw=1.0, ls='-.', marker='^', ms=2.0, label='Δ_range')

    ax.set_xlabel(xlabel, fontsize=6, labelpad=2)
    ax.set_ylabel('S (MHz⁻¹)', color=CS, fontsize=5.5, labelpad=2)
    ax.tick_params(axis='y', colors=CS, labelsize=5.5)
    ax2.set_ylabel('R  /  Δ_range(MHz)', fontsize=5, labelpad=2)
    ax2.tick_params(axis='y', labelsize=5.5)

    sp(ax)
    # combined legend
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, loc='best', fontsize=5, ncol=1,
              handlelength=1.0)

    ax.text(-0.22, 1.11, panel_labels[k], transform=ax.transAxes,
            fontsize=8, fontweight='bold', va='top')

# ── Row 2: 2-D heatmaps dOt_fall × fallLen ────────────────────────
row2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], wspace=0.46)

hmaps = [
    ('S (MHz⁻¹)', g_S,   CMAP_S,   CS,   '(h)'),
    ('Ripple R',  g_R,   CMAP_R,   CR,   '(i)'),
    ('Δ_range (MHz)', g_rng, CMAP_RNG, CRG, '(j)'),
]
for k, (title, G, cmap, ac, plab) in enumerate(hmaps):
    ax = fig.add_subplot(row2[k])
    vmin, vmax = np.nanmin(G), np.nanmax(G)
    im = ax.pcolormesh(FG2, FT2, G, cmap=cmap,
                       vmin=vmin, vmax=vmax, shading='auto')
    cb = plt.colorbar(im, ax=ax, pad=0.03, fraction=0.046)
    cb.ax.tick_params(labelsize=5.5)
    cb.set_label(title, fontsize=6, labelpad=2)
    ax.set_xscale('log')
    ax.set_xlabel(r'$\dot\Omega(\tau_T)$ (MHz/µs)', fontsize=6)
    ax.set_ylabel(r'$\tau_f$ (µs)', fontsize=6)
    ax.set_title(f'2-D: {title}', fontsize=7, color=ac, pad=3)
    sp(ax)
    ax.text(-0.22, 1.11, plab, transform=ax.transAxes,
            fontsize=8, fontweight='bold', va='top')

# ── Row 3: scaling law verification ───────────────────────────────
row3 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[3], wspace=0.50)

# (k) S vs dOt_fall: expect S ∝ 1/dOt_fall at small values (steep fall → sharp sigmoid)
ax3a = fig.add_subplot(row3[0])
mask_v = np.isfinite(fg_S) & (fg_S > 0) & (fg_vals < 0.05)
ax3a.scatter(fg_vals, fg_S, color=CS, s=14, zorder=5, label='Simulated')
if mask_v.sum() > 3:
    c = np.polyfit(np.log(fg_vals[mask_v]), np.log(fg_S[mask_v]), 1)
    xf = np.logspace(np.log10(fg_vals[0]), np.log10(fg_vals[-1]), 200)
    ax3a.plot(xf, np.exp(c[1]) * xf**c[0], '--', color=CS, lw=1.2,
              label=f'slope {c[0]:.2f}')
ax3a.set_xscale('log'); ax3a.set_yscale('log')
ax3a.set_xlabel(r'$\dot\Omega(\tau_T)$ (MHz/µs)', fontsize=6)
ax3a.set_ylabel('S (MHz⁻¹)', fontsize=6)
ax3a.set_title(r'S vs $\dot\Omega(\tau_T)$', fontsize=7, color=CS)
ax3a.legend(fontsize=5.5)
sp(ax3a)
ax3a.text(-0.22, 1.11, '(k)', transform=ax3a.transAxes,
          fontsize=8, fontweight='bold', va='top')

# (l) Range vs freqMax: expect Δ_range ≈ freqMax
ax3b = fig.add_subplot(row3[1])
mask_r = np.isfinite(fm_rng)
ax3b.scatter(fm_vals, fm_rng, color=CRG, s=14, zorder=5, label='Simulated')
xf = np.array([fm_vals[0], fm_vals[-1]])
ax3b.plot(xf, xf, '--', color='k', lw=1.2, label=r'$\Delta_{\rm range}=\omega_D^{\rm max}$')
ax3b.set_xlabel(r'$\omega_D^{\rm max}$ (MHz)', fontsize=6)
ax3b.set_ylabel(r'$\Delta_{\rm range}$ (MHz)', fontsize=6)
ax3b.set_title(r'$\Delta_{\rm range}$ vs $\omega_D^{\rm max}$', fontsize=7, color=CRG)
ax3b.legend(fontsize=5.5)
sp(ax3b)
ax3b.text(-0.22, 1.11, '(l)', transform=ax3b.transAxes,
          fontsize=8, fontweight='bold', va='top')

# (m) S_min per fallLen from 2-D grid
ax3c = fig.add_subplot(row3[2])
S_min_per_ft = np.nanmin(g_S, axis=1)
ax3c.scatter(FT2, S_min_per_ft, color=CS, s=14, zorder=5, label='S_min')
mask_sm = np.isfinite(S_min_per_ft) & (S_min_per_ft > 0)
if mask_sm.sum() > 3:
    c2 = np.polyfit(np.log(FT2[mask_sm]), np.log(S_min_per_ft[mask_sm]), 1)
    xf2 = np.linspace(FT2[0], FT2[-1], 200)
    ax3c.semilogy(xf2, np.exp(c2[1]) * xf2**c2[0], '--', color=CS, lw=1.2,
                  label=f'slope {c2[0]:.2f}')
ax3c.set_yscale('log')
ax3c.set_xlabel(r'$\tau_f$ (µs)', fontsize=6)
ax3c.set_ylabel(r'$S_{\rm min}$ (MHz⁻¹)', fontsize=6)
ax3c.set_title(r'$S_{\rm min}$ vs $\tau_f$', fontsize=7, color=CS)
ax3c.legend(fontsize=5.5)
sp(ax3c)
ax3c.text(-0.22, 1.11, '(m)', transform=ax3c.transAxes,
          fontsize=8, fontweight='bold', va='top')

# ── Global title & metric box ─────────────────────────────────────
fig.text(0.5, 0.975,
         'ATM Pulse: Parameter Dependence of Sensitivity, Ripple and Range',
         ha='center', va='top', fontsize=8.5, fontweight='bold')

defn = (
    r'$S=\max|\partial P/\partial\Delta|$'
    r'$\quad R=(P_{\max}-P_{\min})/\bar P_{\rm pl}$'
    r'$\quad \Delta_{\rm range}={\rm span}\{P>0.85\bar P_{\rm pl}\}$'
)
fig.text(0.5, 0.955, defn, ha='center', va='top', fontsize=7,
         color='#444444')

out = './atm_parameter_dependence.pdf'
plt.savefig(out, dpi=300, bbox_inches='tight')
# Also save PNG for preview
out_png = './atm_parameter_dependence.png'
plt.savefig(out_png, dpi=200, bbox_inches='tight')
print(f"Saved → {out}")
print(f"Saved → {out_png}")