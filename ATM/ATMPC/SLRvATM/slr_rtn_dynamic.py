"""
Monte Carlo Robustness: ATM Pulse — Dynamic RTN (Random Telegraph Noise)
Ω_k → Ω_k(1 + δ_k),  δ_k ∈ ±A,  switching rate γ

4 columns × 3 rows:
  Columns: A = 10%, 25%, 50%, 100%  of Ω_peak
  Rows:    γT = 0.1 (quasistatic), 1.0 (intermediate), 10.0 (motional narrowing)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import time

# ─────────────────────────────────────────────
# Minimal inline ATMPulse (no external dependency)
# ─────────────────────────────────────────────
from scipy.optimize import root_scalar

class ATMPulse:
    def __init__(self, pulseLen, riseLen, fallLen,
                       ampMax, freqMax,
                       riseGrad, fallGrad,
                       riseFunc, fallFunc,
                       amp_noise_array=None,
                       noise_mode='multiplicative'):
        self.pulseLen = pulseLen
        self.riseLen  = riseLen
        self.fallLen  = fallLen
        self.midLen   = max(0.0, pulseLen - riseLen - fallLen)
        self.ampMax   = ampMax
        self.freqMax  = freqMax

        def InvFunc(f):
            if f is np.sinh: return np.arcsinh
            if f is np.tan:  return np.arctan
            raise ValueError

        self.riseGrad    = (ampMax / riseLen * riseGrad) if riseLen > 0 else 0.0
        self.fallGrad    = (ampMax / fallLen * fallGrad) if fallLen > 0 else 0.0
        self.riseFunc    = riseFunc
        self.riseInvFunc = InvFunc(riseFunc)
        self.fallFunc    = fallFunc
        self.fallInvFunc = InvFunc(fallFunc)
        self.dt          = 1 / (4 * np.pi * freqMax) if freqMax > 0 else 1e-6
        self.amp_noise_array = amp_noise_array
        self.noise_mode      = noise_mode
        self._createPulse()

    @staticmethod
    def _eq(b, A, t, d0, func):
        return b - func(A * b / d0) / t

    @staticmethod
    def _solveB(A, t, d0, func):
        if d0 == 0 or t == 0: return None
        lo, hi = 1e-10, 15
        if ATMPulse._eq(lo,A,t,d0,func) * ATMPulse._eq(hi,A,t,d0,func) > 0:
            return None
        sol = root_scalar(ATMPulse._eq, args=(A,t,d0,func), bracket=(lo,hi), method='brentq')
        return sol.root if sol.converged else None

    def _createPulse(self):
        dt = self.dt
        rTA = np.arange(0, self.riseLen, dt) if self.riseLen > 0 else np.array([])
        mTA = np.arange(0, self.midLen,  dt) if self.midLen  > 0 else np.array([])
        fTA = np.arange(0, self.fallLen, dt) if self.fallLen > 0 else np.array([])

        if self.riseLen > 0:
            rB = ATMPulse._solveB(self.ampMax, self.riseLen, self.riseGrad, self.riseInvFunc)
            rA = self.riseGrad / rB if rB else 0
            ampRise = rA * self.riseFunc(rB * rTA)
        else:
            ampRise = np.array([])

        ampMid  = np.full_like(mTA, self.ampMax)

        if self.fallLen > 0:
            fB = ATMPulse._solveB(self.ampMax, self.fallLen, self.fallGrad, self.fallInvFunc)
            fA = self.fallGrad / fB if fB else 0
            ampFall = (fA * self.fallFunc(fB * fTA))[::-1]
        else:
            ampFall = np.array([])

        self.amplitudeData = np.concatenate([ampRise, ampMid, ampFall])

        noise = self.amp_noise_array
        if noise is not None:
            noise = noise[:len(self.amplitudeData)]
            if len(noise) < len(self.amplitudeData):
                noise = np.pad(noise, (0, len(self.amplitudeData)-len(noise)))
            if self.noise_mode == 'multiplicative':
                noisy = np.clip(self.amplitudeData * (1.0 + noise), 0, None)
            else:
                noisy = np.clip(self.amplitudeData + noise, 0, None)
        else:
            noisy = self.amplitudeData

        highArr   = np.full_like(rTA, self.freqMax)
        changeArr = (-self.freqMax / self.midLen * mTA + self.freqMax) if self.midLen > 0 else np.array([])
        lowArr    = np.zeros_like(fTA)
        self.frequencyDataRight = np.concatenate([highArr, changeArr, lowArr])

        fi = np.cumsum(self.frequencyDataRight) * dt
        fi -= fi[-1]
        pd = noisy * np.exp(-2j * np.pi * fi)
        self.pulseDataRightReal = np.real(pd)
        self.pulseDataRightImag = np.imag(pd)


# ─────────────────────────────────────────────
# Parameters  (matching the reference figure)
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

N_MC = 256

# RTN amplitudes (fraction of Ω_max)
AMPLS       = [0.10, 0.25, 0.50, 1.00]
AMPL_LABELS = [r'$A = 10\%$', r'$A = 25\%$', r'$A = 50\%$', r'$A = 100\%$']

# γT values
GAMMA_T_VALS   = [0.1, 1.0, 10.0]
GAMMA_T_LABELS = [r'$\gamma T = 0.1$  (quasistatic)',
                  r'$\gamma T = 1.0$  (intermediate)',
                  r'$\gamma T = 10.0$  (motional narrowing)']
GAMMA_T_SHORT  = [r'$\gamma T=0.1$ (quasistatic)',
                  r'$\gamma T=1.0$ (intermediate)',
                  r'$\gamma T=10.0$ (motional narrowing)']

rng = np.random.default_rng(42)

# ─────────────────────────────────────────────
# Build nominal pulse
# ─────────────────────────────────────────────
print("Building nominal pulse …")
nom    = ATMPulse(PULSE_LEN, RISE_LEN, FALL_LEN,
                  AMP_MAX, FREQ_MAX, RISE_GRAD, FALL_GRAD,
                  np.tan, np.tan)
N_pts  = len(nom.amplitudeData)
dt_val = nom.dt
T_total = N_pts * dt_val   # actual simulated time (μs)
print(f"  N_pts={N_pts},  dt={dt_val*1e3:.3f} ns,  T_total={T_total:.2f} μs")

detuning_array = np.arange(-DETUNING_RANGE,
                            DETUNING_RANGE + DETUNING_STEP/2,
                            DETUNING_STEP)
N_det = len(detuning_array)

# ─────────────────────────────────────────────
# Fast SU(2) propagator
# ─────────────────────────────────────────────
def evolve(Rx_full, Ry_full, det_arr=None):
    if det_arr is None:
        det_arr = detuning_array
    Rx = Rx_full[::SKIP]
    Ry = Ry_full[::SKIP]
    dt = dt_val * SKIP
    D  = len(det_arr)
    psi = np.zeros((D, 2), dtype=complex)
    psi[:, 1] = 1.0
    for i in range(len(Rx)):
        hx  = -np.pi * (-Rx[i]) * dt
        hy  = -np.pi * ( Ry[i]) * dt
        hz  = -np.pi * det_arr  * dt
        mag = np.sqrt(hx**2 + hy**2 + hz**2)
        cm  = np.cos(mag)
        sm  = np.where(mag > 1e-12, np.sin(mag)/mag, 1.0)
        a, b = psi[:, 0].copy(), psi[:, 1].copy()
        psi[:, 0] = (cm - 1j*sm*hz)*a + (-1j*sm*(hx - 1j*hy))*b
        psi[:, 1] = (-1j*sm*(hx + 1j*hy))*a + (cm + 1j*sm*hz)*b
    return np.abs(psi[:, 0])**2

def run_pulse(noise_array):
    p = ATMPulse(PULSE_LEN, RISE_LEN, FALL_LEN,
                 AMP_MAX, FREQ_MAX, RISE_GRAD, FALL_GRAD,
                 np.tan, np.tan,
                 amp_noise_array=noise_array,
                 noise_mode='multiplicative')
    return evolve(p.pulseDataRightReal, p.pulseDataRightImag)


# ─────────────────────────────────────────────
# RTN noise generator
#   γ  = switching rate [per μs]  (so p_switch = γ·dt per step)
#   A  = amplitude (fractional)
#   starts at +A or -A with equal probability
# ─────────────────────────────────────────────
def rtn_sequence(gamma, A, rng_obj):
    """Return length-N_pts RTN sequence δ_k ∈ {-A, +A}."""
    p_switch = gamma * dt_val   # probability of switching in one dt step
    state = rng_obj.choice([-1, 1])
    seq = np.empty(N_pts)
    for i in range(N_pts):
        if rng_obj.random() < p_switch:
            state = -state
        seq[i] = state
    return seq * A


def mc_rtn(gamma, A_frac, n_mc):
    """Run n_mc RTN realisations; return (n_mc, N_det) array."""
    out = np.zeros((n_mc, N_det))
    for k in range(n_mc):
        noise = rtn_sequence(gamma, A_frac, rng)
        out[k] = run_pulse(noise)
        if (k+1) % 50 == 0:
            print(f"    {k+1}/{n_mc}")
    return out


def qs_mean(A_frac):
    """
    Quasistatic average: P_QS(Δ) = 0.5*[P(Δ, +A) + P(Δ, -A)].
    RTN with γT→0 flips once per experiment so the device sees
    either +A or −A for the whole pulse.
    """
    p_plus  = run_pulse(np.full(N_pts, +A_frac))
    p_minus = run_pulse(np.full(N_pts, -A_frac))
    return 0.5 * (p_plus + p_minus)


# ─────────────────────────────────────────────
# Nominal curve
# ─────────────────────────────────────────────
prob_nom = evolve(nom.pulseDataRightReal, nom.pulseDataRightImag)
print(f"  Nominal max P = {prob_nom.max():.5f}")


# ─────────────────────────────────────────────
# Nominal metrics on fine grid
# ─────────────────────────────────────────────
print("Computing nominal metrics …")
det_fine  = np.arange(-1.5, 1.5, 0.002)
prob_fine = evolve(nom.pulseDataRightReal, nom.pulseDataRightImag, det_fine)
grad_fine = np.gradient(prob_fine, det_fine)
sensitivity = float(1.0 / np.max(np.abs(grad_fine)))
tol = 0.5
high_idx = np.where(prob_fine > 1.0 - tol)[0]
delta_range = abs(det_fine[high_idx[0]]) if len(high_idx) else float('nan')
print(f"  S={sensitivity:.4f} MHz⁻¹,  Δ_range={delta_range:.4f} MHz")



# ─────────────────────────────────────────────
# Run all MC simulations
# ─────────────────────────────────────────────
# γ from γT:  γ = γT / T_total
results = {}   # (gamma_t_idx, amp_idx) → (n_mc, N_det)
qs_means = {}  # amp_idx → (N_det,)

print("\nComputing quasistatic means …")
for ai, A in enumerate(AMPLS):
    print(f"  A={A*100:.0f}%")
    qs_means[ai] = qs_mean(A)

print("\nRunning Monte Carlo …")
for gi, gT in enumerate(GAMMA_T_VALS):
    gamma = gT / T_total   # switching rate [per μs]
    for ai, A in enumerate(AMPLS):
        print(f"  γT={gT}, A={A*100:.0f}%  (γ={gamma:.4f} μs⁻¹)")
        results[(gi, ai)] = mc_rtn(gamma, A, N_MC)

print("\nAll done. Plotting …")

# ─────────────────────────────────────────────
# Colour palette — matches reference image
# ─────────────────────────────────────────────
PALETTE = [
    ('#2ca02c', '#a8dba8'),   # green  — 10%
    ('#b5bd00', '#e6e88a'),   # olive  — 25%
    ('#f39c12', '#f8d49a'),   # orange — 50%
    ('#d62728', '#f2a3a3'),   # red    — 100%
]

# ─────────────────────────────────────────────
# Figure: 3 rows × 4 columns
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(18, 13))
fig.patch.set_facecolor('white')

gs = gridspec.GridSpec(3, 4, figure=fig,
                       hspace=0.42, wspace=0.20,
                       left=0.06, right=0.97,
                       top=0.91, bottom=0.06)

# TB (time-bandwidth product)
TB = T_total * (2 * FREQ_MAX)   # rough estimate
transition_kHz = (delta_range * 1e3) if not np.isnan(delta_range) else float('nan')

for gi, gT in enumerate(GAMMA_T_VALS):
    for ai, A in enumerate(AMPLS):
        ax = fig.add_subplot(gs[gi, ai])
        c_dark, c_light = PALETTE[ai]

        mc  = results[(gi, ai)]
        mn  = mc.mean(axis=0)
        sd  = mc.std(axis=0)
        qs  = qs_means[ai]

        # ±2σ band
        ax.fill_between(detuning_array,
                        np.clip(mn - 2*sd, 0, 1),
                        np.clip(mn + 2*sd, 0, 1),
                        color=c_light, alpha=0.35, linewidth=0,
                        label=r'$\pm\sigma,\;\pm2\sigma$')
        # ±σ band
        ax.fill_between(detuning_array,
                        np.clip(mn - sd, 0, 1),
                        np.clip(mn + sd, 0, 1),
                        color=c_light, alpha=0.65, linewidth=0)

        # Quasistatic mean (dashed grey)
        ax.plot(detuning_array, qs,
                color=c_dark, alpha=0.35, lw=1.1, ls='--', zorder=3,
                label='QS mean')

        # MC mean
        ax.plot(detuning_array, mn,
                color=c_dark, lw=1.8, zorder=4,
                label=r'$\langle P \rangle$')

        # Nominal
        ax.plot(detuning_array, prob_nom,
                color='black', lw=2.4, zorder=5,
                label=r'Nominal ($A=0$)')

        # Reference lines
        ax.axhline(0.99, color='gray', ls=':', lw=0.6, alpha=0.45)
        ax.axhline(0.01, color='gray', ls=':', lw=0.6, alpha=0.45)

        # Blue dashed vertical lines (transition edges from nominal)
        for sign in [0, -1]:
            ax.axvline(sign * delta_range, color='#4488cc',
                       ls='--', lw=0.8, alpha=0.55)

        # Light blue shaded passband
        ax.axvspan(-delta_range, 0,
                   color='#cce5ff', alpha=0.18, zorder=0)

        ax.set_xlim(-DETUNING_RANGE, DETUNING_RANGE)
        ax.set_ylim(-0.05, 1.15)
        ax.set_yticks([0, 0.5, 1.0])
        ax.tick_params(labelsize=9)

        # Column headers (top row only)
        if gi == 0:
            ax.set_title(AMPL_LABELS[ai], fontsize=12, fontweight='bold', pad=6)

        # Row labels (right side)
        if ai == 3:
            ax.annotate(f'$\\gamma T={gT}$',
                        xy=(1.02, 0.5), xycoords='axes fraction',
                        fontsize=10, fontweight='bold', va='center',
                        rotation=-90, annotation_clip=False)

        # Axis labels
        if gi == 2:
            ax.set_xlabel(r'$\Delta$ [MHz]', fontsize=11)
        if ai == 0:
            ax.set_ylabel(r'$P(\Delta)$', fontsize=11)

        # γT annotation inside panel (top-left)
        regime = ['quasistatic', 'intermediate', 'motional narrowing'][gi]
        ax.text(0.03, 0.97,
                rf'$\gamma T={gT}$ ({regime})',
                transform=ax.transAxes,
                fontsize=8, va='top', ha='left',
                color='#333333',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7, ec='none'))

        # Legend (first panel only per row)
        if gi == 0:
            leg_handles = [
                mlines.Line2D([0],[0], color='black', lw=2.4,
                               label=r'Nominal ($A=0$)'),
                mpatches.Patch(facecolor=c_light, alpha=0.7,
                               label=r'$\pm\sigma,\;\pm2\sigma$'),
                mlines.Line2D([0],[0], color=c_dark, lw=1.8,
                               label=r'$\langle P \rangle$'),
                mlines.Line2D([0],[0], color=c_dark, alpha=0.35, lw=1.1, ls='--',
                               label='QS mean'),
            ]
            ax.legend(handles=leg_handles, fontsize=7.5,
                      loc='upper right', framealpha=0.90,
                      edgecolor='#cccccc')

# ─────────────────────────────────────────────
# Super-title
# ─────────────────────────────────────────────
fig.suptitle(
    rf'Dynamic RTN  $\Omega_k \to \Omega_k(1+\delta_k),\ \ \delta_k \in \pm A,\ \ '
    rf'\text{{switching rate}}\ \gamma$'
    '\n'
    r'Rows: $\gamma T$ from quasistatic ($\ll 1$) to motional narrowing ($\gg 1$)'
    '\n'
    rf'$T={T_total:.1f}\,\mu$s,  '
    #rf'TB$\approx{TB:.0f}$,  '
    rf'$N={N_MC}$,  '
    rf'$\Delta_{{\rm range}}={delta_range*1e3:.0f}\,\rm{{kHz}}$,  '
    rf'S$\approx{sensitivity*1e3:.0f}\,\rm{{kHz}}$',
    fontsize=12, fontweight='bold', y=1.00
)

out_path = './slr_rtn_dynamic_noise.png'
plt.savefig(out_path, dpi=180, bbox_inches='tight', facecolor='white')
print(f"Saved → {out_path}")
