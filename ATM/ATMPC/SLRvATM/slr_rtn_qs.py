"""
Quasistatic Rabi Offset Robustness: ATM Pulse
Ω → Ω_nom · 10^(δ/20),  δ ∈ ±A_dB  (static, log-scale)

Models a *population* of qubits each with a fixed Rabi miscalibration.
No time-varying noise — purely quasistatic (γT → 0).

3 columns: A_dB = 3, 6, 10 dB
Each panel shows the full MC ensemble + QS mean + nominal.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from scipy.optimize import root_scalar

# ─────────────────────────────────────────────
# ATMPulse
# ─────────────────────────────────────────────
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
        sol = root_scalar(ATMPulse._eq, args=(A,t,d0,func),
                          bracket=(lo,hi), method='brentq')
        return sol.root if sol.converged else None

    def _createPulse(self):
        dt = self.dt
        rTA = np.arange(0, self.riseLen, dt) if self.riseLen > 0 else np.array([])
        mTA = np.arange(0, self.midLen,  dt) if self.midLen  > 0 else np.array([])
        fTA = np.arange(0, self.fallLen, dt) if self.fallLen > 0 else np.array([])

        if self.riseLen > 0:
            rB = ATMPulse._solveB(self.ampMax, self.riseLen, self.riseGrad, self.riseInvFunc)
            print(f"  rise: B={rB:.3f}" if rB else "  rise: no solution for B")
            rA = self.riseGrad / rB if rB else 0
            ampRise = rA * self.riseFunc(rB * rTA)
        else:
            ampRise = np.array([])

        ampMid = np.full_like(mTA, self.ampMax)

        if self.fallLen > 0:
            fB = ATMPulse._solveB(self.ampMax, self.fallLen, self.fallGrad, self.fallInvFunc)
            print(f"  fall: B={fB:.3f}" if fB else "  fall: no solution for B")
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
            # noise is already a linear gain factor 10^(δ_dB/20)
            noisy = np.clip(self.amplitudeData * noise, 0, None)
        else:
            noisy = self.amplitudeData

        highArr   = np.full_like(rTA, self.freqMax)
        changeArr = ((-self.freqMax / self.midLen * mTA + self.freqMax)
                     if self.midLen > 0 else np.array([]))
        lowArr    = np.zeros_like(fTA)
        self.frequencyDataRight = np.concatenate([highArr, changeArr, lowArr])

        fi = np.cumsum(self.frequencyDataRight) * dt
        fi -= fi[-1]
        pd = noisy * np.exp(-2j * np.pi * fi)
        self.pulseDataRightReal = np.real(pd)
        self.pulseDataRightImag = np.imag(pd)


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

# Three physically motivated dB levels
AMPLS_DB    = [3.0, 6.0, 10.0]
AMPL_LABELS = [r'$\pm 3\,\mathrm{dB}$',
               r'$\pm 6\,\mathrm{dB}$',
               r'$\pm 10\,\mathrm{dB}$']

def db_to_gain(db): return 10**(db / 20.0)

# MC samples = number of qubits in the population
N_MC = 512

rng = np.random.default_rng(42)

# ─────────────────────────────────────────────
# Build nominal pulse
# ─────────────────────────────────────────────
print("Building nominal pulse …")
nom     = ATMPulse(PULSE_LEN, RISE_LEN, FALL_LEN,
                   AMP_MAX, FREQ_MAX, RISE_GRAD, FALL_GRAD,
                   np.tan, np.tan)
N_pts   = len(nom.amplitudeData)
dt_val  = nom.dt
T_total = N_pts * dt_val
print(f"  N_pts={N_pts}, dt={dt_val*1e3:.3f} ns, T={T_total:.2f} μs")

detuning_array = np.arange(-DETUNING_RANGE,
                            DETUNING_RANGE + DETUNING_STEP/2,
                            DETUNING_STEP)
N_det = len(detuning_array)

# ─────────────────────────────────────────────
# SU(2) propagator
# ─────────────────────────────────────────────
def evolve(Rx, Ry, det_arr=None):
    if det_arr is None:
        det_arr = detuning_array
    dt = dt_val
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

def run_pulse_gain(gain_scalar):
    """Run pulse with a single static gain applied uniformly."""
    gain_arr = np.full(N_pts, gain_scalar)
    p = ATMPulse(PULSE_LEN, RISE_LEN, FALL_LEN,
                 AMP_MAX, FREQ_MAX, RISE_GRAD, FALL_GRAD,
                 np.tan, np.tan,
                 amp_noise_array=gain_arr,
                 noise_mode='multiplicative')
    return evolve(p.pulseDataRightReal, p.pulseDataRightImag)

# ─────────────────────────────────────────────
# Quasistatic population MC
#   Each "qubit" draws a static dB offset uniformly from [-A_dB, +A_dB]
#   (uniform in dB = uniform in log space, matching real device spread)
# ─────────────────────────────────────────────
def mc_population(A_dB, n_mc):
    """
    Sample n_mc qubits, each with a fixed Rabi gain drawn
    uniformly in dB from [-A_dB, +A_dB].
    Returns (n_mc, N_det) array.
    """
    db_offsets = rng.uniform(-A_dB, +A_dB, size=n_mc)
    gains      = 10**(db_offsets / 20.0)
    out = np.zeros((n_mc, N_det))
    for k, g in enumerate(gains):
        out[k] = run_pulse_gain(g)
        if (k+1) % 100 == 0:
            print(f"    {k+1}/{n_mc}")
    return out, db_offsets

def qs_mean(A_dB):
    """Exact QS mean: average of the two extreme gains ±A_dB."""
    p_hi = run_pulse_gain(db_to_gain(+A_dB))
    p_lo = run_pulse_gain(db_to_gain(-A_dB))
    return 0.5 * (p_hi + p_lo)

# ─────────────────────────────────────────────
# Nominal metrics
# ─────────────────────────────────────────────
print("Computing nominal metrics …")
det_fine  = np.arange(-1.5, 1.5, 0.002)
prob_fine = evolve(nom.pulseDataRightReal, nom.pulseDataRightImag, det_fine)
grad_fine = np.gradient(prob_fine, det_fine)
sensitivity = float(1.0 / np.max(np.abs(grad_fine)))
tol = 0.5
high_idx    = np.where(prob_fine > 1.0 - tol)[0]
delta_range = abs(det_fine[high_idx[0]]) if len(high_idx) else float('nan')
print(f"  S={sensitivity*1e3:.1f} kHz,  Δ_range={delta_range*1e3:.0f} kHz")

prob_nom = evolve(nom.pulseDataRightReal, nom.pulseDataRightImag)

# ─────────────────────────────────────────────
# Run simulations
# ─────────────────────────────────────────────
results  = {}
qs_means_arr = {}

print("\nComputing QS means …")
for ai, A_dB in enumerate(AMPLS_DB):
    qs_means_arr[ai] = qs_mean(A_dB)

print("\nRunning population MC …")
for ai, A_dB in enumerate(AMPLS_DB):
    print(f"  A={A_dB:.0f} dB  "
          f"(Ω ∈ [{db_to_gain(-A_dB):.3f}×, {db_to_gain(+A_dB):.3f}×])")
    results[ai], _ = mc_population(A_dB, N_MC)

print("\nPlotting …")

# ─────────────────────────────────────────────
# Figure: 1 row × 3 columns
# ─────────────────────────────────────────────
PALETTE = [
    ('#2ca02c', '#a8dba8'),   # green  — ±3 dB
    ('#f39c12', '#f8d49a'),   # orange — ±6 dB
    ('#d62728', '#f2a3a3'),   # red    — ±10 dB
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5),
                          gridspec_kw=dict(wspace=0.22,
                                           left=0.07, right=0.97,
                                           top=0.82, bottom=0.13))
fig.patch.set_facecolor('white')

TB = T_total * (2 * FREQ_MAX)

for ai, (A_dB, ax) in enumerate(zip(AMPLS_DB, axes)):
    c_dark, c_light = PALETTE[ai]

    mc = results[ai]
    mn = mc.mean(axis=0)
    sd = mc.std(axis=0)
    qs = qs_means_arr[ai]

    g_lo = db_to_gain(-A_dB)
    g_hi = db_to_gain(+A_dB)

    # Bands
    ax.fill_between(detuning_array,
                    np.clip(mn - 2*sd, 0, 1),
                    np.clip(mn + 2*sd, 0, 1),
                    color=c_light, alpha=0.35, linewidth=0)
    ax.fill_between(detuning_array,
                    np.clip(mn - sd, 0, 1),
                    np.clip(mn + sd, 0, 1),
                    color=c_light, alpha=0.65, linewidth=0)

    # QS mean (faded column colour, dashed — your style)
    ax.plot(detuning_array, qs,
            color=c_dark, alpha=0.35, lw=1.4, ls='--', zorder=3)

    # Population MC mean
    ax.plot(detuning_array, mn,
            color=c_dark, lw=2.0, zorder=4)

    # Nominal
    ax.plot(detuning_array, prob_nom,
            color='black', lw=2.4, zorder=5)

    # Reference lines
    ax.axhline(0.99, color='gray', ls=':', lw=0.6, alpha=0.45)
    ax.axhline(0.01, color='gray', ls=':', lw=0.6, alpha=0.45)

    # Passband shading
    for sign in [0, -1]:
        ax.axvline(sign * delta_range, color='#4488cc',
                   ls='--', lw=0.8, alpha=0.55)
    ax.axvspan(-delta_range, 0, color='#cce5ff', alpha=0.18, zorder=0)

    ax.set_xlim(-DETUNING_RANGE, DETUNING_RANGE)
    ax.set_ylim(-0.05, 1.15)
    ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(labelsize=10)
    ax.set_xlabel(r'$\Delta$ [MHz]', fontsize=12)
    if ai == 0:
        ax.set_ylabel(r'$P(\Delta)$', fontsize=12)

    ax.set_title(
        f'{AMPL_LABELS[ai]}\n'
        rf'$\Omega \in [{g_lo:.3f}\times,\;{g_hi:.2f}\times]\;\Omega_{{\rm nom}}$',
        fontsize=11, fontweight='bold', pad=6)

    # Legend (all panels — each has its own colour)
    leg_handles = [
        mlines.Line2D([0],[0], color='black', lw=2.4,
                       label=r'Nominal ($\delta=0$)'),
        mpatches.Patch(facecolor=c_light, alpha=0.7,
                       label=r'$\pm\sigma,\;\pm2\sigma$'),
        mlines.Line2D([0],[0], color=c_dark, lw=2.0,
                       label=r'$\langle P \rangle$ (population)'),
        mlines.Line2D([0],[0], color=c_dark, alpha=0.35, lw=1.4, ls='--',
                       label=r'QS mean (extremes)'),
    ]
    ax.legend(handles=leg_handles, fontsize=8.5,
              loc='upper right', framealpha=0.92,
              edgecolor='#cccccc')

fig.suptitle(
    rf'Quasistatic Rabi Population Spread — '
    rf'$\Omega \to \Omega_{{\rm nom}}\cdot10^{{\delta/20}},\ '
    rf'\delta\sim\mathcal{{U}}(-A_{{\rm dB}},\,+A_{{\rm dB}})$'
    '\n'
    rf'$N={N_MC}$,  '
    rf'$\Delta_{{\rm range}}={delta_range*1e3:.0f}\,\rm{{kHz}}$,  '
    rf'S$\approx{sensitivity*1e3:.0f}\,\rm{{kHz}}$  '
    r'[$\gamma T\ll 1$]',
    fontsize=12, fontweight='bold', y=1.02
)

out_path = './slr_rtn_quasistatic_population.png'
plt.savefig(out_path, dpi=180, bbox_inches='tight', facecolor='white')
print(f"Saved → {out_path}")
