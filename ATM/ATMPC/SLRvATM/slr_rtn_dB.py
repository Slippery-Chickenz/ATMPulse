"""
Monte Carlo Robustness: ATM Pulse — Static dB-scale Rabi offset
Ω_k → Ω_nom · 10^(δ/20),  δ ∈ ±A_dB  (RTN in log/dB space, quasistatic)

4 columns × 3 rows:
  Columns: A_dB = 3, 6, 10, 20 dB
  Rows:    γT = 0.1 (quasistatic), 1.0 (intermediate), 10.0 (motional narrowing)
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
# ATMPulse class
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
                # noise array here is already the linear gain factor (10^(δ/20))
                # so we multiply directly: Ω_noisy = Ω_nom * gain
                noisy = np.clip(self.amplitudeData * noise, 0, None)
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

N_MC = 256

# dB amplitude levels — symmetric in log space
# ±3 dB  → gain ∈ [0.708, 1.413]  (~±41% in linear)
# ±6 dB  → gain ∈ [0.501, 1.995]  (~×0.5 to ×2, the "realistic" case)
# ±10 dB → gain ∈ [0.316, 3.162]
# ±20 dB → gain ∈ [0.100, 10.00]  (extreme miscalibration)
AMPLS_DB      = [0.5, 1.0, 3.0, 6.0]
AMPL_LABELS   = [r'$A = \pm 0.5\,\mathrm{dB}$',
                 r'$A = \pm 1.0\,\mathrm{dB}$',
                 r'$A = \pm 3.0\,\mathrm{dB}$',
                 r'$A = \pm 6.0\,\mathrm{dB}$']

# Linear gain equivalents for annotation
def db_to_gain(db): return 10**(db/20.0)

GAMMA_T_VALS  = [0.1, 1.0, 10.0]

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
def evolve(Rx_full, Ry_full, det_arr=None):
    if det_arr is None:
        det_arr = detuning_array
    Rx = Rx_full
    Ry = Ry_full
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

def run_pulse(gain_array):
    """gain_array: linear multiplier applied to amplitude (10^(δ_dB/20))"""
    p = ATMPulse(PULSE_LEN, RISE_LEN, FALL_LEN,
                 AMP_MAX, FREQ_MAX, RISE_GRAD, FALL_GRAD,
                 np.tan, np.tan,
                 amp_noise_array=gain_array,
                 noise_mode='multiplicative')
    return evolve(p.pulseDataRightReal, p.pulseDataRightImag)

# ─────────────────────────────────────────────
# dB-space RTN sequence
# δ_k ∈ {-A_dB, +A_dB}  →  gain_k = 10^(δ_k/20)
# ─────────────────────────────────────────────
def rtn_sequence_dB(gamma, A_dB, rng_obj):
    p_switch = gamma * dt_val
    state = rng_obj.choice([-1, 1])
    seq = np.empty(N_pts)
    for i in range(N_pts):
        if rng_obj.random() < p_switch:
            state = -state
        seq[i] = state
    # convert dB states to linear gain
    return 10**((seq * A_dB) / 20.0)

def mc_rtn_dB(gamma, A_dB, n_mc):
    out = np.zeros((n_mc, N_det))
    for k in range(n_mc):
        gain = rtn_sequence_dB(gamma, A_dB, rng)
        out[k] = run_pulse(gain)
        if (k+1) % 50 == 0:
            print(f"    {k+1}/{n_mc}")
    return out

def qs_mean_dB(A_dB):
    """QS mean: average of +A_dB and -A_dB static gain pulses"""
    g_plus  = np.full(N_pts, db_to_gain(+A_dB))
    g_minus = np.full(N_pts, db_to_gain(-A_dB))
    return 0.5 * (run_pulse(g_plus) + run_pulse(g_minus))

# ─────────────────────────────────────────────
# Nominal metrics
# ─────────────────────────────────────────────
print("Computing nominal metrics …")
det_fine  = np.arange(-1.5, 1.5, 0.002)
prob_fine = evolve(nom.pulseDataRightReal, nom.pulseDataRightImag, det_fine)
grad_fine = np.gradient(prob_fine, det_fine)
sensitivity = float(1.0 / np.max(np.abs(grad_fine)))
tol = 0.5
high_idx = np.where(prob_fine > 1.0 - tol)[0]
delta_range = abs(det_fine[high_idx[0]]) if len(high_idx) else float('nan')
print(f"  S={sensitivity*1e3:.1f} kHz,  Δ_range={delta_range*1e3:.0f} kHz")

prob_nom = evolve(nom.pulseDataRightReal, nom.pulseDataRightImag)

# ─────────────────────────────────────────────
# Run simulations
# ─────────────────────────────────────────────
results  = {}
qs_means = {}

print("\nComputing quasistatic means …")
for ai, A_dB in enumerate(AMPLS_DB):
    print(f"  A={A_dB:.0f} dB  (gain: {db_to_gain(-A_dB):.3f}× to {db_to_gain(+A_dB):.3f}×)")
    qs_means[ai] = qs_mean_dB(A_dB)

print("\nRunning Monte Carlo …")
for gi, gT in enumerate(GAMMA_T_VALS):
    gamma = gT / T_total
    for ai, A_dB in enumerate(AMPLS_DB):
        print(f"  γT={gT}, A={A_dB:.0f} dB")
        results[(gi, ai)] = mc_rtn_dB(gamma, A_dB, N_MC)

print("\nPlotting …")

# ─────────────────────────────────────────────
# Plot
# ─────────────────────────────────────────────
PALETTE = [
    ('#2ca02c', '#a8dba8'),
    ('#b5bd00', '#e6e88a'),
    ('#f39c12', '#f8d49a'),
    ('#d62728', '#f2a3a3'),
]

fig = plt.figure(figsize=(18, 13))
fig.patch.set_facecolor('white')
gs = gridspec.GridSpec(3, 4, figure=fig,
                       hspace=0.42, wspace=0.20,
                       left=0.06, right=0.97,
                       top=0.91, bottom=0.06)

TB = T_total * (2 * FREQ_MAX)

for gi, gT in enumerate(GAMMA_T_VALS):
    for ai, A_dB in enumerate(AMPLS_DB):
        ax = fig.add_subplot(gs[gi, ai])
        c_dark, c_light = PALETTE[ai]

        mc = results[(gi, ai)]
        mn = mc.mean(axis=0)
        sd = mc.std(axis=0)
        qs = qs_means[ai]

        ax.fill_between(detuning_array,
                        np.clip(mn - 2*sd, 0, 1),
                        np.clip(mn + 2*sd, 0, 1),
                        color=c_light, alpha=0.35, linewidth=0)
        ax.fill_between(detuning_array,
                        np.clip(mn - sd, 0, 1),
                        np.clip(mn + sd, 0, 1),
                        color=c_light, alpha=0.65, linewidth=0)

        # QS mean — faded version of column colour (keep your style)
        ax.plot(detuning_array, qs,
                color=c_dark, alpha=0.35, lw=1.1, ls='--', zorder=3,
                label='QS mean')

        ax.plot(detuning_array, mn,
                color=c_dark, lw=1.8, zorder=4,
                label=r'$\langle P \rangle$')

        ax.plot(detuning_array, prob_nom,
                color='black', lw=2.4, zorder=5,
                label=r'Nominal ($A=0$)')

        ax.axhline(0.99, color='gray', ls=':', lw=0.6, alpha=0.45)
        ax.axhline(0.01, color='gray', ls=':', lw=0.6, alpha=0.45)

        for sign in [0, -1]:
            ax.axvline(sign * delta_range, color='#4488cc',
                       ls='--', lw=0.8, alpha=0.55)
        ax.axvspan(-delta_range, 0, color='#cce5ff', alpha=0.18, zorder=0)

        ax.set_xlim(-DETUNING_RANGE, DETUNING_RANGE)
        ax.set_ylim(-0.05, 1.15)
        ax.set_yticks([0, 0.5, 1.0])
        ax.tick_params(labelsize=9)

        if gi == 0:
            # Show dB label and the linear gain range it corresponds to
            g_lo = db_to_gain(-A_dB)
            g_hi = db_to_gain(+A_dB)
            ax.set_title(
                f'{AMPL_LABELS[ai]}\n'
                rf'$(\Omega \in [{g_lo:.2f}\times,\,{g_hi:.2f}\times]\,\Omega_{{\rm nom}})$',
                fontsize=10, fontweight='bold', pad=6)

        if ai == 3:
            ax.annotate(f'$\\gamma T={gT}$',
                        xy=(1.02, 0.5), xycoords='axes fraction',
                        fontsize=10, fontweight='bold', va='center',
                        rotation=-90, annotation_clip=False)

        if gi == 2:
            ax.set_xlabel(r'$\Delta$ [MHz]', fontsize=11)
        if ai == 0:
            ax.set_ylabel(r'$P(\Delta)$', fontsize=11)

        regime = ['quasistatic', 'intermediate', 'motional narrowing'][gi]
        ax.text(0.03, 0.97,
                rf'$\gamma T={gT}$ ({regime})',
                transform=ax.transAxes,
                fontsize=8, va='top', ha='left',
                color='#333333',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7, ec='none'))

        # Legend — first panel of each row (your original style)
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

fig.suptitle(
    rf'Dynamic RTN  $\Omega_k \to \Omega_{{\rm nom}}\cdot 10^{{\delta/20}},\ \ '
    rf'\delta_k \in \pm A_{{\rm dB}}\ \ (\text{{multiplicative, log-scale}})$'
    '\n'
    r'Rows: $\gamma T$ from quasistatic ($\ll 1$) to motional narrowing ($\gg 1$)'
    '\n'
    rf'$T={T_total:.1f}\,\mu$s,  '
    rf'$N={N_MC}$,  '
    rf'$\Delta_{{\rm range}}={delta_range*1e3:.0f}\,\rm{{kHz}}$,  '
    rf'S$\approx{sensitivity*1e3:.0f}\,\rm{{kHz}}$',
    fontsize=12, fontweight='bold', y=1.00
)

out_path = './slr_rtn_LOWdB.png'
plt.savefig(out_path, dpi=180, bbox_inches='tight', facecolor='white')
print(f"Saved → {out_path}")
