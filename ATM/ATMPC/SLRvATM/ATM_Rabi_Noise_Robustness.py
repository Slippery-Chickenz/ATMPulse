"""
Monte Carlo Robustness: ATM Pulse vs. Rabi Frequency Noise
Optimised: analytic SU(2) propagator, vectorised over detunings, 4x subsampled.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from ATMPulse import ATMPulse
import time

# ─────────────────────────────────────────────
# Parameters
# ─────────────────────────────────────────────
PULSE_LEN = 30.0
RISE_LEN  =  5.0
FALL_LEN  = 15.0
AMP_MAX   =  1.0
FREQ_MAX  =  0.6
RISE_GRAD =  0.5
FALL_GRAD =  0.6

DETUNING_RANGE = 0.9
DETUNING_STEP  = 0.015
SKIP = 4       # time-step subsampling factor

N_MC   = 100
SIGMAS = [0.01, 0.05, 0.10]
SIGMA_LABELS = [r'$\sigma = 1\%\ \Omega_{\rm peak}$',
                r'$\sigma = 5\%\ \Omega_{\rm peak}$',
                r'$\sigma = 10\%\ \Omega_{\rm peak}$']

rng = np.random.default_rng(42)

# ─────────────────────────────────────────────
# Build nominal pulse
# ─────────────────────────────────────────────
print("Building nominal pulse …")
nom = ATMPulse(PULSE_LEN, RISE_LEN, FALL_LEN,
               AMP_MAX, FREQ_MAX, RISE_GRAD, FALL_GRAD,
               np.tan, np.tan)
N_pts = len(nom.amplitudeData)
dt_fine = nom.dt
dt = dt_fine * SKIP
print(f"  {N_pts} fine points → {N_pts//SKIP} after skip={SKIP}, dt={dt*1e3:.3f} ns")

detuning_array = np.arange(-DETUNING_RANGE,
                            DETUNING_RANGE + DETUNING_STEP/2,
                            DETUNING_STEP)
N_det = len(detuning_array)

# ─────────────────────────────────────────────
# Fast SU(2) evolution — vectorised over detunings
# ─────────────────────────────────────────────
def evolve(Rx_full, Ry_full):
    Rx = Rx_full[::SKIP]
    Ry = Ry_full[::SKIP]
    N  = len(Rx)
    psi = np.zeros((N_det, 2), dtype=complex)
    psi[:, 1] = 1.0   # |down>
    for i in range(N):
        hx  = -np.pi * (-Rx[i]) * dt
        hy  = -np.pi * ( Ry[i]) * dt
        hz  = -np.pi * detuning_array * dt
        mag = np.sqrt(hx**2 + hy**2 + hz**2)
        cm  = np.cos(mag)
        sm  = np.where(mag > 1e-12, np.sin(mag) / mag, 1.0)
        a, b = psi[:, 0].copy(), psi[:, 1].copy()
        psi[:, 0] = (cm - 1j*sm*hz)*a + (-1j*sm*(hx - 1j*hy))*b
        psi[:, 1] = (-1j*sm*(hx + 1j*hy))*a + (cm + 1j*sm*hz)*b
    return np.abs(psi[:, 0])**2


def apply_noise_and_evolve(noise_array):
    p = ATMPulse(PULSE_LEN, RISE_LEN, FALL_LEN,
                 AMP_MAX, FREQ_MAX, RISE_GRAD, FALL_GRAD,
                 np.tan, np.tan, amp_noise_array=noise_array)
    return evolve(p.pulseDataRightReal, p.pulseDataRightImag)


# ─────────────────────────────────────────────
# Nominal
# ─────────────────────────────────────────────
print("Nominal curve …")
t0 = time.time()
prob_nom = evolve(nom.pulseDataRightReal, nom.pulseDataRightImag)
print(f"  done in {time.time()-t0:.2f}s, max P = {prob_nom.max():.5f}")

# ─────────────────────────────────────────────
# Monte Carlo loops
# ─────────────────────────────────────────────
results = {}
for si, frac in enumerate(SIGMAS):
    sa = frac * AMP_MAX
    # WHITE
    print(f"\n── White σ={frac*100:.0f}%  ({N_MC} shots) ──")
    mc_w = np.zeros((N_MC, N_det))
    for k in range(N_MC):
        noise = rng.normal(0, sa, N_pts)
        mc_w[k] = apply_noise_and_evolve(noise)
        if (k+1) % 25 == 0:
            print(f"   {k+1}/{N_MC}")
    results[('white', si)] = mc_w

    # BROWNIAN
    print(f"── Brownian σ={frac*100:.0f}%  ({N_MC} shots) ──")
    mc_b = np.zeros((N_MC, N_det))
    for k in range(N_MC):
        steps = rng.normal(0, sa / np.sqrt(N_pts), N_pts)
        noise = np.cumsum(steps) - np.cumsum(steps).mean()
        mc_b[k] = apply_noise_and_evolve(noise)
        if (k+1) % 25 == 0:
            print(f"   {k+1}/{N_MC}")
    results[('brown', si)] = mc_b

print("\nAll done. Plotting …")

# ─────────────────────────────────────────────
# Plot — 2×3 panel, mirror uploaded figure style
# ─────────────────────────────────────────────
PALETTE = [
    ('#2ca02c', '#a8dba8'),   # green
    ('#e07b00', '#f5c885'),   # orange
    ('#c0392b', '#f0a8a8'),   # red
]

fig = plt.figure(figsize=(15, 8.5))
fig.patch.set_facecolor('white')
gs  = gridspec.GridSpec(2, 3, figure=fig,
                        hspace=0.46, wspace=0.19,
                        left=0.07, right=0.98,
                        top=0.87, bottom=0.09)

row_labels = [
    r'White noise  $\xi_k \sim \mathcal{N}(0,\,\sigma^2)$ i.i.d.',
    r'Slow drift  (Brownian motion)',
]
noise_keys = ['white', 'brown']

for row, (nkey, nlabel) in enumerate(zip(noise_keys, row_labels)):
    for col, (frac, slabel) in enumerate(zip(SIGMAS, SIGMA_LABELS)):
        ax = fig.add_subplot(gs[row, col])
        c_dark, c_light = PALETTE[col]
        mc = results[(nkey, col)]
        mn = mc.mean(axis=0)
        sd = mc.std(axis=0)

        # ±2σ band
        ax.fill_between(detuning_array,
                        np.clip(mn - 2*sd, 0, 1),
                        np.clip(mn + 2*sd, 0, 1),
                        color=c_light, alpha=0.38, linewidth=0)
        # ±1σ band
        ax.fill_between(detuning_array,
                        np.clip(mn - sd, 0, 1),
                        np.clip(mn + sd, 0, 1),
                        color=c_light, alpha=0.68, linewidth=0)
        # mean
        ax.plot(detuning_array, mn,
                color=c_dark, lw=1.5)
        # nominal
        ax.plot(detuning_array, prob_nom,
                color='black', lw=2.2)

        # tolerance dashes
        ax.axhline(0.99, color='gray', ls=':', lw=0.7, alpha=0.5)
        ax.axhline(0.01, color='gray', ls=':', lw=0.7, alpha=0.5)

        ax.set_xlim(-DETUNING_RANGE, DETUNING_RANGE)
        ax.set_ylim(-0.04, 1.14)
        ax.set_yticks([0, 0.5, 1.0])
        ax.tick_params(labelsize=9.5)

        if row == 1:
            ax.set_xlabel(r'$\Delta$ [MHz]', fontsize=11)
        if col == 0:
            ax.set_ylabel(r'$P(\Delta)$', fontsize=11)

        ax.set_title(f'{nlabel}\n{slabel}', fontsize=9.8, pad=5)

        # legend in first panel of each row
        if col == 0:
            leg_handles = [
                plt.Line2D([0],[0], color='black', lw=2.2,
                            label=r'Nominal ($\sigma=0$)'),
                plt.matplotlib.patches.Patch(
                    facecolor=c_light, alpha=0.7,
                    label=r'$\pm\sigma,\;\pm2\sigma$'),
                plt.Line2D([0],[0], color=c_dark, lw=1.5,
                            label=r'$\langle P \rangle$'),
            ]
            ax.legend(handles=leg_handles, fontsize=8.5,
                      loc='lower left', framealpha=0.88,
                      edgecolor='#cccccc')

fig.suptitle(
    f'Stochastic Rabi Noise — Monte Carlo ($N_{{\\rm mc}} = {N_MC}$ shots per panel)\n'
    rf'$\tau_T = {PULSE_LEN:.0f}\,\mu$s, '
    rf'$\tau_r = {RISE_LEN:.0f}\,\mu$s, '
    rf'$\tau_f = {FALL_LEN:.0f}\,\mu$s, '
    rf'$\Omega^{{\rm max}} = {AMP_MAX:.1f}$ MHz, '
    rf'$\omega_D^{{\rm max}} = {FREQ_MAX:.1f}$ MHz',
    fontsize=12, fontweight='bold', y=0.975
)

out = '/mnt/user-data/outputs/ATM_Rabi_Noise_Robustness.png'
plt.savefig(out, dpi=180, bbox_inches='tight', facecolor='white')
print(f"Saved → {out}")
