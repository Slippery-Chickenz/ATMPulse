"""
Monte Carlo Robustness: ATM Pulse — Additive vs. Multiplicative Rabi Noise
4 rows × 3 columns:
  Row 0: Additive    + White noise
  Row 1: Additive    + Brownian drift
  Row 2: Multiplicative + White noise
  Row 3: Multiplicative + Brownian drift
Columns: σ = 1%, 5%, 10% of Ω_peak

Title shows: τ_r, τ_f, Ω_max, ω_D_max, Ω̇(0), Ω̇(τ_T)
Annotations show nominal S and Δ_range on each panel.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from ATMPulse_both import ATMPulse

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
SKIP = 4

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
N_pts   = len(nom.amplitudeData)
dt_fine = nom.dt
dt      = dt_fine * SKIP
print(f"  {N_pts} pts → {N_pts//SKIP} after skip={SKIP}, dt={dt*1e3:.3f} ns")

# Actual rise/fall gradients stored in the pulse object
rise_grad_val = nom.riseGrad   # Ω̇(0)  in MHz/µs
fall_grad_val = nom.fallGrad   # Ω̇(τT) in MHz/µs (magnitude)

# MC detuning array
detuning_array = np.arange(-DETUNING_RANGE,
                            DETUNING_RANGE + DETUNING_STEP / 2,
                            DETUNING_STEP)
N_det = len(detuning_array)

# Fine detuning array for metric computation
det_fine = np.arange(-1.5, 1.5, 0.002)
N_fine   = len(det_fine)

# ─────────────────────────────────────────────
# Fast SU(2) propagator — vectorised over detunings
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
prob_fine = evolve(nom.pulseDataRightReal, nom.pulseDataRightImag, det_fine)
grad_fine = np.gradient(prob_fine, det_fine)

# Sensitivity: max |dP/dΔ| (MHz^-1)
sensitivity = float(np.max(np.abs(grad_fine)))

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
print(f"  Ω̇(0)           = {rise_grad_val:.4f} MHz/µs")
print(f"  Ω̇(τT)          = {fall_grad_val:.4f} MHz/µs")

# Nominal curve on MC detuning grid for plotting
print("Nominal curve (MC grid) …")
prob_nom = evolve(nom.pulseDataRightReal, nom.pulseDataRightImag)

# ─────────────────────────────────────────────
# Run all Monte Carlo simulations
# ─────────────────────────────────────────────
results = {}
for mode in ['additive', 'multiplicative']:
    for si, frac in enumerate(SIGMAS):
        sa = frac * AMP_MAX
        print(f"\n── {mode}  White  σ={frac*100:.0f}% ──")
        results[('white', mode, si)] = mc_white(sa, mode, N_MC)
        print(f"── {mode}  Brownian  σ={frac*100:.0f}% ──")
        results[('brown', mode, si)] = mc_brown(sa, mode, N_MC)

print("\nAll done. Plotting …")

# ─────────────────────────────────────────────
# Plot — 4 rows × 3 cols
# ─────────────────────────────────────────────
PALETTE = [
    ('#2ca02c', '#a8dba8'),   # green  — σ=1%
    ('#e07b00', '#f5c885'),   # orange — σ=5%
    ('#c0392b', '#f0a8a8'),   # red    — σ=10%
]

ROWS = [
    ('white', 'additive',       r'Additive white noise  $\xi_k \sim \mathcal{N}(0,\,\sigma^2)$ i.i.d.'),
    ('brown', 'additive',       r'Additive slow drift  (Brownian motion)'),
    ('white', 'multiplicative', r'Multiplicative white noise  $\xi_k \sim \mathcal{N}(0,\,\sigma^2)$ i.i.d.'),
    ('brown', 'multiplicative', r'Multiplicative slow drift  (Brownian motion)'),
]

fig = plt.figure(figsize=(15, 17))
fig.patch.set_facecolor('white')
gs  = gridspec.GridSpec(4, 3, figure=fig,
                        hspace=0.55, wspace=0.19,
                        left=0.07, right=0.98,
                        top=0.92, bottom=0.05)

# Dividing line between additive and multiplicative halves
fig.add_artist(plt.matplotlib.lines.Line2D(
    [0.03, 0.97], [0.505, 0.505],
    transform=fig.transFigure,
    color='#aaaaaa', lw=1.2, ls='--'))

# Metrics annotation text (shown once, top-right of figure)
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

        # Shaded bands
        ax.fill_between(detuning_array,
                        np.clip(mn - 2*sd, 0, 1),
                        np.clip(mn + 2*sd, 0, 1),
                        color=c_light, alpha=0.38, linewidth=0)
        ax.fill_between(detuning_array,
                        np.clip(mn - sd, 0, 1),
                        np.clip(mn + sd, 0, 1),
                        color=c_light, alpha=0.68, linewidth=0)
        ax.plot(detuning_array, mn,      color=c_dark,  lw=1.5)
        ax.plot(detuning_array, prob_nom, color='black', lw=2.2)

        # Tolerance lines
        ax.axhline(0.99, color='gray', ls=':', lw=0.7, alpha=0.5)
        ax.axhline(0.01, color='gray', ls=':', lw=0.7, alpha=0.5)

        # Vertical line at sensitivity inflection point (max grad on fine grid)
        sens_det = det_fine[np.argmax(np.abs(grad_fine))]
        ax.axvline(sens_det, color='#555555', ls='--', lw=0.8, alpha=0.6)

        # Δ_range bracket: horizontal arrow on top
        ax.annotate('', xy=(-delta_range/2, 1.07), xytext=(delta_range/2, 1.07),
                    xycoords='data', textcoords='data',
                    arrowprops=dict(arrowstyle='<->', color='#333333',
                                   lw=1.0, mutation_scale=6))
        ax.text(0, 1.10, rf'$\Delta_{{\rm r}}={delta_range:.2f}$',
                ha='center', va='bottom', fontsize=7.5, color='#333333')

        # Sensitivity annotation: slope line at inflection
        slope_half = 0.08   # half-width in Δ for the slope indicator
        x_s = np.array([sens_det - slope_half, sens_det + slope_half])
        y_s = 0.5 + sensitivity * (x_s - sens_det)
        y_s = np.clip(y_s, -0.02, 1.02)
        ax.plot(x_s, y_s, color='#9b59b6', lw=1.5, ls='-', alpha=0.85)
        ax.text(sens_det + slope_half + 0.02, float(y_s[0]),
                rf'$S={sensitivity:.1f}$',
                ha='left', va='center', fontsize=7.0, color='#9b59b6')

        ax.set_xlim(-DETUNING_RANGE, DETUNING_RANGE)
        ax.set_ylim(-0.04, 1.18)
        ax.set_yticks([0, 0.5, 1.0])
        ax.tick_params(labelsize=9)

        if row == 3:
            ax.set_xlabel(r'$\Delta$ [MHz]', fontsize=11)
        if col == 0:
            ax.set_ylabel(r'$P(\Delta)$', fontsize=11)

        ax.set_title(f'{rlabel}\n{slabel}', fontsize=9.5, pad=4)

        if col == 0:
            leg_handles = [
                plt.Line2D([0],[0], color='black', lw=2.2,
                           label=r'Nominal ($\sigma=0$)'),
                plt.matplotlib.patches.Patch(
                    facecolor=c_light, alpha=0.7,
                    label=r'$\pm\sigma,\;\pm2\sigma$'),
                plt.Line2D([0],[0], color=c_dark, lw=1.5,
                           label=r'$\langle P \rangle$'),
                plt.Line2D([0],[0], color='#9b59b6', lw=1.5,
                           label=r'Sensitivity slope'),
                plt.Line2D([0],[0], color='#555555', lw=0.9, ls='--',
                           label=r'Inflection $\Delta$'),
            ]
            ax.legend(handles=leg_handles, fontsize=7.5,
                      loc='lower left', framealpha=0.88,
                      edgecolor='#cccccc')

# Section labels
fig.text(0.005, 0.74, 'Additive\nnoise',
         va='center', ha='left', fontsize=11, fontweight='bold',
         rotation=90, color='#333333')
fig.text(0.005, 0.26, 'Multiplicative\nnoise',
         va='center', ha='left', fontsize=11, fontweight='bold',
         rotation=90, color='#333333')

# ── Suptitle: pulse params + gradients ──
fig.suptitle(
    f'Stochastic Rabi Noise — Monte Carlo ($N_{{\\rm mc}} = {N_MC}$ shots per panel)\n'
    rf'$\tau_T = {PULSE_LEN:.0f}\,\mu$s, '
    rf'$\tau_r = {RISE_LEN:.0f}\,\mu$s, '
    rf'$\tau_f = {FALL_LEN:.0f}\,\mu$s, '
    rf'$\Omega^{{\rm max}} = {AMP_MAX:.1f}$ MHz, '
    rf'$\omega_D^{{\rm max}} = {FREQ_MAX:.1f}$ MHz, '
    rf'$\dot{{\Omega}}(0) = {rise_grad_val:.3f}$ MHz/$\mu$s, '
    rf'$\dot{{\Omega}}(\tau_T) = {fall_grad_val:.3f}$ MHz/$\mu$s',
    fontsize=11.5, fontweight='bold', y=0.975
)

# Metrics subtitle (below suptitle)
fig.text(0.5, 0.955, metrics_str,
         ha='center', va='top', fontsize=10.5,
         color='#222222',
         bbox=dict(boxstyle='round,pad=0.3', facecolor='#f5f5f5',
                   edgecolor='#cccccc', lw=0.8))

out_fig = '/mnt/user-data/outputs/ATM_Rabi_Noise_Additive_vs_Multiplicative.png'
plt.savefig(out_fig, dpi=180, bbox_inches='tight', facecolor='white')
print(f"Saved → {out_fig}")
