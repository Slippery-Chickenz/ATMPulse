"""
Monte Carlo Robustness: ATM Pulse — Additive vs. Multiplicative Rabi Noise
4 rows × 3 columns:
  Row 0: Additive    + White noise
  Row 1: Additive    + Brownian drift
  Row 2: Multiplicative + White noise
  Row 3: Multiplicative + Brownian drift
Columns: σ = 1%, 5%, 10% of Ω_peak
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from ATMPulse_both import ATMPulse
import time

# ─────────────────────────────────────────────
# Parameters
# ─────────────────────────────────────────────
PULSE_LEN = 30.0
RISE_LEN  =  5.0
FALL_LEN  = 18.0
AMP_MAX   =  1.0
FREQ_MAX  =  0.6
RISE_GRAD =  0.5
FALL_GRAD =  0.1

DETUNING_RANGE = 0.9
DETUNING_STEP  = 0.015
SKIP = 1

N_MC   = 300
SIGMAS = [0.1, 0.25, 0.5, 1.0]
SIGMA_LABELS = [r'$\sigma = 10\%\ \Omega^{\max}$',
                r'$\sigma = 25\%\ \Omega^{\max}$',
                r'$\sigma = 50\%\ \Omega^{\max}$',
                r'$\sigma = 100\%\ \Omega^{\max}$']

rng = np.random.default_rng(42)

# ─────────────────────────────────────────────
# Build nominal pulse
# ─────────────────────────────────────────────
print("Building nominal pulse …")
nom = ATMPulse(PULSE_LEN, RISE_LEN, FALL_LEN,
               AMP_MAX, FREQ_MAX, RISE_GRAD, FALL_GRAD,
               np.tan, np.tan)
N_pts   = len(nom.amplitudeData)
dt_fine = nom.dt
dt      = dt_fine * SKIP
print(f"  {N_pts} pts → {N_pts//SKIP} after skip={SKIP}, dt={dt*1e3:.3f} ns")

detuning_array = np.arange(-DETUNING_RANGE,
                            DETUNING_RANGE + DETUNING_STEP/2,
                            DETUNING_STEP)
N_det = len(detuning_array)

# ─────────────────────────────────────────────
# Fast SU(2) propagator (vectorised over detunings)
# ─────────────────────────────────────────────
def evolve(Rx_full, Ry_full, det_arr=None):
    """Evolve |down> through the pulse for every detuning in det_arr."""
    if det_arr is None:
        det_arr = detuning_array
    Rx = Rx_full[::SKIP]
    Ry = Ry_full[::SKIP]
    N  = len(Rx)
    D  = len(det_arr)
    psi = np.zeros((D, 2), dtype=complex)
    psi[:, 1] = 1.0   # |down>
    for i in range(N):
        hx  = -np.pi * (-Rx[i]) * dt
        hy  = -np.pi * ( Ry[i]) * dt
        hz  = -np.pi * det_arr  * dt
        mag = np.sqrt(hx**2 + hy**2 + hz**2)
        cm  = np.cos(mag)
        sm  = np.where(mag > 1e-12, np.sin(mag) / mag, 1.0)
        a, b = psi[:, 0].copy(), psi[:, 1].copy()
        psi[:, 0] = (cm - 1j*sm*hz)*a + (-1j*sm*(hx - 1j*hy))*b
        psi[:, 1] = (-1j*sm*(hx + 1j*hy))*a + (cm + 1j*sm*hz)*b
    return np.abs(psi[:, 0])**2

def run_pulse(noise_array, mode):
    p = ATMPulse(PULSE_LEN, RISE_LEN, FALL_LEN,
                 AMP_MAX, FREQ_MAX, RISE_GRAD, FALL_GRAD,
                 np.tan, np.tan,
                 amp_noise_array=noise_array,
                 noise_mode=mode)
    return evolve(p.pulseDataRightReal, p.pulseDataRightImag)


def mc_white(sigma_abs, mode, n_mc):
    out = np.zeros((n_mc, N_det))
    for k in range(n_mc):
        noise = rng.normal(0, sigma_abs, N_pts)
        out[k] = run_pulse(noise, mode)
        if (k+1) % 25 == 0:
            print(f"    {k+1}/{n_mc}")
    return out


def mc_brown(sigma_abs, mode, n_mc):
    out = np.zeros((n_mc, N_det))
    for k in range(n_mc):
        steps = rng.normal(0, sigma_abs / np.sqrt(N_pts), N_pts)
        noise = np.cumsum(steps)
        noise -= noise.mean()
        out[k] = run_pulse(noise, mode)
        if (k+1) % 25 == 0:
            print(f"    {k+1}/{n_mc}")
    return out

# ─────────────────────────────────────────────
# Compute nominal metrics on fine grid
# ─────────────────────────────────────────────
print("Nominal curve (fine grid for metrics) …")
det_fine = np.arange(-1.5, 1.5, 0.002)
N_fine   = len(det_fine)
prob_fine = evolve(nom.pulseDataRightReal, nom.pulseDataRightImag, det_fine)
grad_fine = np.gradient(prob_fine, det_fine)

# Sensitivity: max |dP/dΔ| (MHz)
sensitivity = float(1/np.max(np.abs(grad_fine)))

# Range: 2 × |Δ at which P first exceeds 1 - tol| (EvolvePulse convention)
# This gives the full excitation window assuming the sigmoidal is centred
tol = 0.01
high_idx = np.where(prob_fine > 1 - tol)[0]
if len(high_idx):
    delta_range = 2.0 * abs(det_fine[high_idx[0]])
else:
    delta_range = float('nan')

print(f"  Sensitivity S  = {sensitivity:.4f} MHz⁻¹")
print(f"  Δ_range        = {delta_range:.4f} MHz")



# ─────────────────────────────────────────────
# Run all simulations
# ─────────────────────────────────────────────
print("Nominal …")
prob_nom = evolve(nom.pulseDataRightReal, nom.pulseDataRightImag)
print(f"  max P = {prob_nom.max():.5f}")

# results[(noise_type, noise_mode, sigma_idx)]
results = {}
for mode in ['multiplicative']:
    for si, frac in enumerate(SIGMAS):
        sa = frac * AMP_MAX
        print(f"White  σ={frac*100:.0f}% ──")
        results[('white', mode, si)] = mc_white(sa, mode, N_MC)
        print(f"Brownian  σ={frac*100:.0f}% ──")
        results[('brown', mode, si)] = mc_brown(sa, mode, N_MC)

print("\nAll done. Plotting …")

# ─────────────────────────────────────────────
# Plot — 4 rows × 3 cols
# ─────────────────────────────────────────────
PALETTE = [
    ('#2ca02c', '#a8dba8'),   # green   — σ=1%
    ('#b5bd00', '#e6e88a'),   # yellow-green — σ=3–5%
    ('#f39c12', '#f8d49a'),   # orange  — σ=5–7%
    ('#d62728', '#f2a3a3'),   # red     — σ=10%
]

# Row definitions: (noise_key, noise_mode, row_label)
ROWS = [
    ('white', 'multiplicative', r'Multiplicative white noise  $\xi_k \sim \mathcal{N}(0,\,\sigma^2)$ i.i.d.'),
    ('brown', 'multiplicative', r'Multiplicative slow drift  (Brownian motion)'),
]

fig = plt.figure(figsize=(15, 16))
fig.patch.set_facecolor('white')
gs  = gridspec.GridSpec(4, 4, figure=fig,
                        hspace=0.52, wspace=0.19,
                        left=0.07, right=0.98,
                        top=0.94, bottom=0.05)

# Thin dividing line between additive and multiplicative halves
line_y = 0.505   # figure fraction
fig.add_artist(plt.matplotlib.lines.Line2D(
    [0.03, 0.97], [line_y, line_y],
    transform=fig.transFigure,
    color='#aaaaaa', lw=1.2, ls='--'))

metrics_str = (
    rf'Nominal pulse metrics:   '
    rf'$S = {sensitivity:.2f}\ \rm{{MHz}}^{{-1}}$,   '
    rf'$\Delta_{{\rm range}} = {delta_range:.3f}\ \rm{{MHz}}$'
)

for row, (nkey, mode, rlabel) in enumerate(ROWS):
    for col, (frac, slabel) in enumerate(zip(SIGMAS, SIGMA_LABELS)):
        ax = fig.add_subplot(gs[row, col])
        c_dark, c_light = PALETTE[col]
        mc = results[(nkey, mode, col)]
        mn = mc.mean(axis=0)
        sd = mc.std(axis=0)

        ax.fill_between(detuning_array,
                        np.clip(mn - 2*sd, 0, 1),
                        np.clip(mn + 2*sd, 0, 1),
                        color=c_light, alpha=0.38, linewidth=0)
        ax.fill_between(detuning_array,
                        np.clip(mn - sd, 0, 1),
                        np.clip(mn + sd, 0, 1),
                        color=c_light, alpha=0.68, linewidth=0)
        ax.plot(detuning_array, mn,   color=c_dark,  lw=1.5)
        ax.plot(detuning_array, prob_nom, color='black', lw=2.2)
        ax.axhline(0.99, color='gray', ls=':', lw=0.7, alpha=0.5)
        ax.axhline(0.01, color='gray', ls=':', lw=0.7, alpha=0.5)

        ax.set_xlim(-DETUNING_RANGE, DETUNING_RANGE)
        ax.set_ylim(-0.04, 1.14)
        ax.set_yticks([0, 0.5, 1.0])
        ax.tick_params(labelsize=9)

        if row == 3:
            ax.set_xlabel(r'$\Delta$ [MHz]', fontsize=11)
        if col == 0:
            ax.set_ylabel(r'$P(\Delta)$', fontsize=11)

        ax.set_title(f'{rlabel}\n{slabel}', fontsize=9.5, pad=4)

        leg_handles = [
            plt.Line2D([0],[0], color='black', lw=2.2,
                        label=r'Nominal ($\sigma=0$)'),
            plt.matplotlib.patches.Patch(
                facecolor=c_light, alpha=0.7,
                label=r'$\pm\sigma,\;\pm2\sigma$'),
            plt.Line2D([0],[0], color=c_dark, lw=1.5,
                        label=r'$\langle P \rangle$'),
        ]
        ax.legend(handles=leg_handles, fontsize=8,
                    loc='upper right', framealpha=0.88,
                    edgecolor='#cccccc')


fig.suptitle(
    f'Stochastic Rabi Noise — Monte Carlo ($N_{{\\rm mc}} = {N_MC}$ shots per panel)\n'
    rf'$\tau_T = {PULSE_LEN:.0f}\,\mu$s, '
    rf'$\tau_r = {RISE_LEN:.0f}\,\mu$s, '
    rf'$\tau_f = {FALL_LEN:.0f}\,\mu$s, '
    rf'$\dot{{\Omega}}(0) = {RISE_GRAD*AMP_MAX/RISE_LEN:.1f}\,\mathrm{{MHz}}^{{2}}$, '
    rf'$\dot{{\Omega}}(\tau_T) = {FALL_GRAD*AMP_MAX/FALL_LEN:.3f}\,\mathrm{{MHz}}^{{2}}$, '
    rf'$\Omega^{{\rm max}} = {AMP_MAX:.1f}\,\mathrm{{MHz}}$, '
    rf'$\omega_D^{{\rm max}} = {FREQ_MAX:.1f}\,\mathrm{{MHz}}$, '
    rf'$S = {sensitivity:.2f}\,\mathrm{{MHz}}$, '
    rf'$\Delta_{{\rm range}} = {delta_range:.3f}\,\mathrm{{MHz}}$',
    fontsize=12, fontweight='bold', y=1
)

out_fig = './ATM_Rabi_Noise_Additive_vs_MultiplicativeHighNoise.png'
plt.savefig(out_fig, dpi=180, bbox_inches='tight', facecolor='white')
print(f"Saved → {out_fig}")
