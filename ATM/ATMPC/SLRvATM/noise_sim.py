"""
noise_sim.py
─────────────
Loads pulses.npz (from pulse_design.py) and produces one dB-noise figure
per pulse:  slr_db_noise.png / grape_db_noise.png / atm_db_noise.png

Noise model (quasistatic, one scalar per shot):
    Omega -> Omega_nom * 10^(delta/20),  delta ~ U(-A_dB, +A_dB)

Each figure: 1x3 panels (±3 dB, ±6 dB, ±10 dB)
Each panel:  nominal (black) | MC mean + bands | QS extremes dashed

Note: SLR and GRAPE are notch pulses (P≈0 inside |Delta|<hw).
      ATM is a step pulse (P≈0 for 0 < Delta < WD_max).
      Each uses its own appropriate frequency axis.

Usage:
    python noise_sim.py              # uses pulses.npz
    python noise_sim.py my_pulses.npz
"""

import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════════
#  NOISE PARAMETERS
# ══════════════════════════════════════════════════════════════════
A_DB_VALS = [3, 6, 10]
N_MC      = 512
N_FREQ    = 300
SEED      = 42
# ══════════════════════════════════════════════════════════════════

npz_path = sys.argv[1] if len(sys.argv) > 1 else 'pulses.npz'
data     = np.load(npz_path)

N_STEPS         = int(data['N_STEPS'])
DT_S            = float(data['DT_S'])
T_US            = float(data['T_US'])
OMEGA_MAX_MHZ    = float(data['OMEGA_MAX_MHZ'])
NOTCH_WIDTH_MHZ  = float(data['NOTCH_WIDTH_MHZ'])
NOTCH_ACTUAL_MHZ = float(data['NOTCH_ACTUAL_MHZ'])
TRANS_MHZ        = float(data['TRANS_MHZ'])
WD_MAX_MHZ       = float(data['WD_MAX_MHZ'])

print(f"Loaded: {npz_path}")
print(f"  N_steps={N_STEPS}, T={T_US} µs, dt={DT_S*1e9:.1f} ns")

# ── Frequency axes ────────────────────────────────────────────────
# SLR/GRAPE: notch centred at Delta=0
hw_notch   = NOTCH_ACTUAL_MHZ / 2
span_notch = hw_notch + 5*TRANS_MHZ
f_notch    = np.linspace(-span_notch, span_notch, N_FREQ)
dn_notch   = 2*np.pi * f_notch * DT_S * 1e6

# ATM: step at Delta=0, stopband 0 -> WD_max
margin_atm = WD_MAX_MHZ * 0.75
f_atm      = np.linspace(-margin_atm, WD_MAX_MHZ + margin_atm, N_FREQ)
dn_atm     = 2*np.pi * f_atm * DT_S * 1e6

# ── Floor masks ───────────────────────────────────────────────────
def floor_notch(P, f):
    """Max P inside notch stopband."""
    return P[np.abs(f) < hw_notch * 0.85].max()

def floor_atm(P, f):
    """Max P inside ATM stopband (0.1 -> 0.9 * WD_max)."""
    mask = (f > 0.1*WD_MAX_MHZ) & (f < 0.9*WD_MAX_MHZ)
    return P[mask].max() if mask.any() else np.nan

# ── Pulse registry ────────────────────────────────────────────────
RUN_GRAPE = bool(data['RUN_GRAPE']) if 'RUN_GRAPE' in data.files else True

pulses = {
    'SLR': {
        'om':      data['slr_om'],
        'ph':      data['slr_ph'],
        'label':   'SLR',
        'outfile': 'slr_db_noise.png',
        'colors':  ['#2ca02c', '#ff7f0e', '#d62728'],
        'f_MHz':   f_notch,
        'dn':      dn_notch,
        'floor_fn': floor_notch,
        'shade_x': (-hw_notch, hw_notch),
        'vlines':  (-hw_notch, hw_notch),
    },
    **({'GRAPE': {
        'om':      np.sqrt(data['grape_u_re']**2 + data['grape_u_im']**2),
        'ph':      np.arctan2(data['grape_u_im'], data['grape_u_re']),
        'label':   f"GRAPE ({int(data['GRAPE_ITERS'])} iters)",
        'outfile': 'grape_db_noise.png',
        'colors':  ['#1f77b4', '#9467bd', '#8c564b'],
        'f_MHz':   f_notch,
        'dn':      dn_notch,
        'floor_fn': floor_notch,
        'shade_x': (-hw_notch, hw_notch),
        'vlines':  (-hw_notch, hw_notch),
    }} if RUN_GRAPE else {}),
    'ATM': {
        'om':      data['atm_om'],
        'ph':      data['atm_ph'],
        'label':   (f"ATM  ($\\Omega_{{\\rm max}}$={OMEGA_MAX_MHZ} MHz, "
                    f"$\\omega_D^{{\\rm max}}/2\\pi$={WD_MAX_MHZ:.0f} MHz, "
                    f"$T_r$={float(data['TR_US']):.0f} µs, "
                    f"$T_c$={float(data['TC_US']):.0f} µs, "
                    f"$T_f$={float(data['TF_US']):.0f} µs)"),
        'outfile': 'atm_db_noise.png',
        'colors':  ['#e377c2', '#7f7f7f', '#bcbd22'],
        'f_MHz':   f_atm,
        'dn':      dn_atm,
        'floor_fn': floor_atm,
        'shade_x': (0.0, WD_MAX_MHZ),   # ATM stopband
        'vlines':  (0.0, WD_MAX_MHZ),
    },
}

def db2lin(a_db): return 10**(a_db/20)

# ══════════════════════════════════════════════════════════════════
#  BLOCH SIMULATOR
# ══════════════════════════════════════════════════════════════════
def simulate(Om_scaled, ph, dn_arr):
    F   = len(dn_arr)
    psi = np.zeros((F, 2), dtype=complex)
    psi[:, 0] = 1.0
    for j in range(len(Om_scaled)):
        nx = Om_scaled[j] * np.cos(ph[j])
        ny = Om_scaled[j] * np.sin(ph[j])
        nz = dn_arr
        th = np.sqrt(nx**2 + ny**2 + nz**2)
        c  = np.where(th>1e-14, np.cos(th/2), 1.0)
        s  = np.where(th>1e-14, np.sin(th/2)/np.where(th>1e-14,th,1.0), 0.0)
        p0 = psi[:,0].copy(); p1 = psi[:,1].copy()
        psi[:,0] = (c-1j*s*nz)*p0 + (-1j*s*(nx-1j*ny))*p1
        psi[:,1] = (-1j*s*(nx+1j*ny))*p0 + (c+1j*s*nz)*p1
    return np.clip(np.abs(psi[:,0])**2, 0.0, 1.0)

# ══════════════════════════════════════════════════════════════════
#  RUN + PLOT
# ══════════════════════════════════════════════════════════════════
Y_LIM         = (-0.04, 1.08)
LEGEND_Y_AXES = (0.70 - Y_LIM[0]) / (Y_LIM[1] - Y_LIM[0])

for key, pdict in pulses.items():
    Om  = pdict['om']
    ph  = pdict['ph']
    f_MHz  = pdict['f_MHz']
    dn     = pdict['dn']
    peak_MHz = Om.max() / (2*np.pi*DT_S*1e6)

    print(f"\n{'='*55}")
    print(f"  {key}  (peak={peak_MHz:.4f} MHz)")
    print(f"{'='*55}")

    P_nom = simulate(Om, ph, dn)

    rng = np.random.default_rng(SEED)
    results = {}
    for A_dB in A_DB_VALS:
        print(f"  ±{A_dB} dB ...", end='', flush=True)
        P_lo = simulate(Om * db2lin(-A_dB), ph, dn)
        P_hi = simulate(Om * db2lin(+A_dB), ph, dn)
        P_qs = (P_lo + P_hi) / 2
        shots = np.zeros((N_MC, len(f_MHz)))
        for i in range(N_MC):
            d = rng.uniform(-A_dB, +A_dB)
            shots[i] = simulate(Om * db2lin(d), ph, dn)
        mu = shots.mean(0); sd = shots.std(0)
        floor = pdict['floor_fn'](mu, f_MHz)
        print(f"  stopband floor = {floor:.4f}")
        results[A_dB] = dict(mu=mu, sd=sd, P_qs=P_qs,
                             lo=db2lin(-A_dB), hi=db2lin(+A_dB))

    # Figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2),
                             sharey=True, sharex=True,
                             gridspec_kw={'wspace': 0.06})
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.07, right=0.98)

    sx0, sx1 = pdict['shade_x']
    vx0, vx1 = pdict['vlines']

    for ax, A_dB, col in zip(axes, A_DB_VALS, pdict['colors']):
        r = results[A_dB]; mu=r['mu']; sd=r['sd']; P_qs=r['P_qs']
        ax.fill_between(f_MHz, np.clip(mu-2*sd,0,1), np.clip(mu+2*sd,0,1),
                        alpha=0.18, color=col)
        ax.fill_between(f_MHz, np.clip(mu-sd,0,1), np.clip(mu+sd,0,1),
                        alpha=0.35, color=col, label=r'$\pm\sigma,\;\pm 2\sigma$')
        ax.plot(f_MHz, mu,    color=col, lw=2.0, label=r'$\langle P \rangle$ (population)')
        ax.plot(f_MHz, P_qs,  color=col, lw=1.4, ls='--', alpha=0.75,
                label=r'QS extremes $(P_{-A}+P_{+A})/2$')
        ax.plot(f_MHz, P_nom, 'k-', lw=2.5, zorder=8, label=r'Nominal ($\delta=0$)')
        ax.axvspan(sx0, sx1, alpha=0.07, color='steelblue', zorder=0)
        ax.axvline(vx0, color='steelblue', ls='--', lw=1.0, alpha=0.55)
        ax.axvline(vx1, color='steelblue', ls='--', lw=1.0, alpha=0.55)
        ax.set_title(
            f'$\\pm{A_dB}$ dB\n'
            f"$\\Omega \\in [{r['lo']:.3f}\\times,\\;{r['hi']:.3f}\\times]"
            r"\;\Omega_{\rm nom}$",
            fontsize=11, pad=8)
        ax.set_xlabel(r'$\Delta$ [MHz]', fontsize=11)
        ax.set_ylim(*Y_LIM); ax.set_xlim(f_MHz[0], f_MHz[-1])
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, loc='upper center',
                  bbox_to_anchor=(0.5, LEGEND_Y_AXES),
                  framealpha=0.88, edgecolor='gray')

    axes[0].set_ylabel(r'$P(\Delta)$', fontsize=12)
    fig.suptitle(
        f'Quasistatic Rabi Population Spread  [{key}]\n'
        r'$\Omega \to \Omega_{\rm nom} \cdot 10^{\delta/20}$,'
        r'  $\delta \sim \mathcal{U}(-A_{\rm dB},\,+A_{\rm dB})$'
        f'  —  $N = {N_MC}$ shots,  '
        f'$N_{{\\rm steps}} = {N_STEPS}$,  '
        r'notch'
        f'$= {NOTCH_ACTUAL_MHZ*1e3:.0f}$ kHz,  '
        r'$S \approx $'
        f'${TRANS_MHZ*1e3:.0f}$ kHz'
        r'$\;\;[\gamma T \ll 1]$',
        fontsize=10, fontweight='bold', y=0.97)

    outfile = pdict['outfile']
    plt.savefig(outfile, dpi=150, bbox_inches='tight')
    print(f"  Saved: {outfile}")
    plt.close()

print("\nDone.")