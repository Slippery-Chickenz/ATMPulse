"""
Combined noise robustness figure: ATM (row 1) vs SLR (row 2)
2 rows x 3 columns — quasistatic Rabi amplitude spread

Noise model:  Omega -> Omega_nom * 10^(delta/20),  delta ~ U(-A_dB, +A_dB)
3 columns:  +-3 dB, +-6 dB, +-10 dB

ATM: step pulse (from slr_rtn_qs.py parameters), P~1 for delta in [-DR, 0]
SLR: inversion notch pulse (TB=30, EPS=1e-5), displayed as
     P_disp(delta) = 1 - P_raw(delta + HW)
     so one transition sits at delta=0, plateau for delta<0, matching ATM.
     TB=30, T=30us => HW=0.5 MHz so left edge at -1.0 MHz (outside +-0.9 axis).

Sensitivity S = 1/max|dP/ddelta|, same definition for both pulses.
ATM: S~67.5 kHz, DR~600 kHz
SLR: S~63.2 kHz, plateau covers full left half of display

Colour scheme: green family (#4fa87a and related tints/shades)
Panel labels: row 1 = (a)(i),(a)(ii),(a)(iii)  row 2 = (b)(i),(b)(ii),(b)(iii)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from scipy.optimize import root_scalar
import sigpy.mri.rf as rf

matplotlib.rcParams.update({
    'font.family':      'sans serif',
    'font.size':        12,
    'axes.linewidth':   0.7,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'xtick.major.size':  3.5,
    'ytick.major.size':  3.5,
    'xtick.direction':  'in',
    'ytick.direction':  'in',
    'xtick.top':        False,
    'ytick.right':      False,
    'axes.spines.top':  True,
    'axes.spines.right': True,
})

# ------------------------------------------------------------------
# COLOUR PALETTE  (green family matching paper style)
# ------------------------------------------------------------------
C_MAIN   = '#4fa87a'          # base green (nominal line & mean)
C_DARK   = '#2d6b4a'          # darker green (population mean)
C_BAND1  = '#a8d9be'          # light green (+-sigma band)
C_BAND2  = '#d4eddf'          # very light green (+-2sigma band)
C_SHADE  = 'grey'         # passband region fill

# ------------------------------------------------------------------
# SHARED SIMULATION PARAMETERS
# ------------------------------------------------------------------
N_MC      = 512
SEED      = 42
rng       = np.random.default_rng(SEED)

A_DB_LIST = [3.0, 6.0, 10.0]

DET_RANGE = 0.9
DET_STEP  = 0.015
det_array = np.arange(-DET_RANGE, DET_RANGE + DET_STEP/2, DET_STEP)
N_det     = len(det_array)
det_fine  = np.arange(-1.5, 1.5, 0.002)

def db_to_gain(db): return 10.0 ** (db / 20.0)

# ==================================================================
# ATM PULSE  (exact implementation from slr_rtn_qs.py)
# ==================================================================
class ATMPulse:
    def __init__(self, pulseLen, riseLen, fallLen,
                 ampMax, freqMax, riseGrad, fallGrad,
                 riseFunc, fallFunc, amp_noise_array=None):
        self.pulseLen = pulseLen
        self.riseLen  = riseLen
        self.fallLen  = fallLen
        self.midLen   = max(0.0, pulseLen - riseLen - fallLen)
        self.ampMax   = ampMax
        self.freqMax  = freqMax

        def InvFunc(f):
            if f is np.tan: return np.arctan
            raise ValueError('Unknown function')

        self.riseGrad    = (ampMax / riseLen * riseGrad) if riseLen > 0 else 0.0
        self.fallGrad    = (ampMax / fallLen * fallGrad) if fallLen > 0 else 0.0
        self.riseFunc    = riseFunc
        self.riseInvFunc = InvFunc(riseFunc)
        self.fallFunc    = fallFunc
        self.fallInvFunc = InvFunc(fallFunc)
        self.dt          = 1.0 / (4.0 * np.pi * freqMax) if freqMax > 0 else 1e-6
        self.amp_noise_array = amp_noise_array
        self._createPulse()

    @staticmethod
    def _eq(b, A, t, d0, func):
        return b - func(A * b / d0) / t

    @staticmethod
    def _solveB(A, t, d0, func):
        if d0 == 0 or t == 0:
            return None
        lo, hi = 1e-10, 15
        if (ATMPulse._eq(lo, A, t, d0, func) *
                ATMPulse._eq(hi, A, t, d0, func)) > 0:
            return None
        sol = root_scalar(ATMPulse._eq, args=(A, t, d0, func),
                          bracket=(lo, hi), method='brentq')
        return sol.root if sol.converged else None

    def _createPulse(self):
        dt  = self.dt
        rTA = np.arange(0, self.riseLen, dt) if self.riseLen > 0 else np.array([])
        mTA = np.arange(0, self.midLen,  dt) if self.midLen  > 0 else np.array([])
        fTA = np.arange(0, self.fallLen, dt) if self.fallLen > 0 else np.array([])

        if self.riseLen > 0:
            rB      = ATMPulse._solveB(self.ampMax, self.riseLen,
                                       self.riseGrad, self.riseInvFunc)
            rA      = self.riseGrad / rB if rB else 0.0
            ampRise = rA * self.riseFunc(rB * rTA)
        else:
            ampRise = np.array([])

        ampMid = np.full_like(mTA, self.ampMax)

        if self.fallLen > 0:
            fB      = ATMPulse._solveB(self.ampMax, self.fallLen,
                                       self.fallGrad, self.fallInvFunc)
            fA      = self.fallGrad / fB if fB else 0.0
            ampFall = (fA * self.fallFunc(fB * fTA))[::-1]
        else:
            ampFall = np.array([])

        self.amplitudeData = np.concatenate([ampRise, ampMid, ampFall])

        noise = self.amp_noise_array
        if noise is not None:
            noise = noise[:len(self.amplitudeData)]
            if len(noise) < len(self.amplitudeData):
                noise = np.pad(noise,
                               (0, len(self.amplitudeData) - len(noise)))
            noisy = np.clip(self.amplitudeData * noise, 0, None)
        else:
            noisy = self.amplitudeData

        highArr   = np.full_like(rTA, self.freqMax)
        changeArr = ((-self.freqMax / self.midLen * mTA + self.freqMax)
                     if self.midLen > 0 else np.array([]))
        lowArr    = np.zeros_like(fTA)
        self.frequencyDataRight = np.concatenate([highArr, changeArr, lowArr])

        fi  = np.cumsum(self.frequencyDataRight) * dt
        fi -= fi[-1]
        pd  = noisy * np.exp(-2j * np.pi * fi)
        self.pulseDataRightReal = np.real(pd)
        self.pulseDataRightImag = np.imag(pd)


# ATM parameters (from slr_rtn_qs.py — fixed, do not change)
PULSE_LEN = 30.0
RISE_LEN  =  5.0
FALL_LEN  = 18.0
AMP_MAX   =  1.0
FREQ_MAX  =  0.6
RISE_GRAD =  0.5
FALL_GRAD =  0.1

print('Building nominal ATM pulse ...')
atm_nom   = ATMPulse(PULSE_LEN, RISE_LEN, FALL_LEN,
                     AMP_MAX, FREQ_MAX, RISE_GRAD, FALL_GRAD,
                     np.tan, np.tan)
N_pts_atm = len(atm_nom.amplitudeData)
dt_atm    = atm_nom.dt
print(f'  N_pts={N_pts_atm}, dt={dt_atm:.4f} us, T={N_pts_atm*dt_atm:.2f} us')


def evolve_atm(Rx, Ry, det_arr=None):
    """Bloch simulation for ATM pulse."""
    if det_arr is None:
        det_arr = det_array
    dt  = dt_atm
    D   = len(det_arr)
    psi = np.zeros((D, 2), dtype=complex)
    psi[:, 1] = 1.0
    for i in range(len(Rx)):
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


def run_atm_gain(g):
    """Run ATM with uniform gain g."""
    noise = np.full(N_pts_atm, g)
    p = ATMPulse(PULSE_LEN, RISE_LEN, FALL_LEN,
                 AMP_MAX, FREQ_MAX, RISE_GRAD, FALL_GRAD,
                 np.tan, np.tan, amp_noise_array=noise)
    return evolve_atm(p.pulseDataRightReal, p.pulseDataRightImag)


# ==================================================================
# SLR PULSE
# Inversion notch, TB=30, EPS=1e-5, T=30 us
# Display: P_disp(delta) = 1 - P_raw(delta + HW)
#   -> plateau P~1 for all delta < 0 within +-0.9 display window
#   -> falling transition at delta = 0
# ==================================================================
T_US_SLR  = 30.0
N_STEPS   = 512
DT_S      = T_US_SLR * 1e-6 / N_STEPS
EPS_SLR   = 1e-5
TB_SLR    = 0.6*T_US_SLR  
HW_SLR    = (TB_SLR / T_US_SLR) / 2.0   # 0.5 MHz

print(f'Building SLR: TB={TB_SLR}, EPS={EPS_SLR:.0e}, HW={HW_SLR:.3f} MHz ...')
pulse_slr = rf.slr.dzrf(N_STEPS, TB_SLR, 'inv', 'ls', EPS_SLR, EPS_SLR)
slr_om    = np.abs(pulse_slr)
slr_ph    = np.angle(pulse_slr)
print(f'  SLR peak = {slr_om.max() / (2*np.pi*DT_S*1e6):.4f} MHz')

# Wide evaluation grid so interpolation always valid after shift
det_slr_eval = np.linspace(-2.5, 2.5, 2000)


def _slr_bloch(om, ph):
    """Evaluate P_raw (ground-state population) on det_slr_eval."""
    dn  = 2.0 * np.pi * det_slr_eval * DT_S * 1e6
    F   = len(dn)
    psi = np.zeros((F, 2), dtype=complex)
    psi[:, 0] = 1.0
    for j in range(len(om)):
        nx = om[j] * np.cos(ph[j])
        ny = om[j] * np.sin(ph[j])
        nz = dn
        th = np.sqrt(nx**2 + ny**2 + nz**2)
        c  = np.where(th > 1e-14, np.cos(th / 2), 1.0)
        s  = np.where(th > 1e-14,
                      np.sin(th / 2) / np.where(th > 1e-14, th, 1.0), 0.0)
        p0 = psi[:, 0].copy()
        p1 = psi[:, 1].copy()
        psi[:, 0] = (c - 1j*s*nz)*p0 + (-1j*s*(nx - 1j*ny))*p1
        psi[:, 1] = (-1j*s*(nx + 1j*ny))*p0 + (c + 1j*s*nz)*p1
    return np.clip(np.abs(psi[:, 0])**2, 0.0, 1.0)


def run_slr_gain(g, det_arr=None):
    """Run SLR with uniform gain g; return displayed probability."""
    if det_arr is None:
        det_arr = det_array
    P_raw = _slr_bloch(slr_om * g, slr_ph)
    return 1.0 - np.interp(det_arr + HW_SLR, det_slr_eval, P_raw)


# ==================================================================
# METRICS  (identical definition for both pulses)
#   S        = 1 / max|dP/ddelta|
#   DR (ATM) = detuning of leftmost point where P > 0.5
# ==================================================================
print('Computing metrics ...')

prob_atm_fine = evolve_atm(atm_nom.pulseDataRightReal,
                            atm_nom.pulseDataRightImag, det_fine)
grad_atm      = np.gradient(prob_atm_fine, det_fine)
S_atm         = 1.0 / np.max(np.abs(grad_atm))
high_atm      = np.where(prob_atm_fine > 0.5)[0]
DR_atm        = abs(det_fine[high_atm[0]]) if len(high_atm) else float('nan')

prob_slr_fine = run_slr_gain(1.0, det_fine)
grad_slr      = np.gradient(prob_slr_fine, det_fine)
S_slr         = 1.0 / np.max(np.abs(grad_slr))

print(f'  ATM: S = {S_atm*1e3:.1f} kHz,  DR = {DR_atm*1e3:.0f} kHz')
print(f'  SLR: S = {S_slr*1e3:.1f} kHz,  plateau covers full left half of display')

prob_atm_nom = evolve_atm(atm_nom.pulseDataRightReal, atm_nom.pulseDataRightImag)
prob_slr_nom = run_slr_gain(1.0)

# ==================================================================
# MONTE CARLO POPULATIONS
# ==================================================================
def mc_population(run_fn, A_dB):
    """N_MC draws of uniform dB offset, return (N_MC, N_det) array."""
    db_off = rng.uniform(-A_dB, +A_dB, N_MC)
    gains  = 10.0 ** (db_off / 20.0)
    out    = np.zeros((N_MC, N_det))
    for k, g in enumerate(gains):
        out[k] = run_fn(g)
    return out


def qs_mean(run_fn, A_dB):
    return 0.5 * (run_fn(db_to_gain(+A_dB)) + run_fn(db_to_gain(-A_dB)))


print('\nRunning ATM Monte Carlo ...')
atm_mc = {}
atm_qs = {}
for A in A_DB_LIST:
    print(f'  +/-{A:.0f} dB ...')
    atm_qs[A] = qs_mean(run_atm_gain, A)
    atm_mc[A] = mc_population(run_atm_gain, A)

print('Running SLR Monte Carlo ...')
slr_mc = {}
slr_qs = {}
for A in A_DB_LIST:
    print(f'  +/-{A:.0f} dB ...')
    slr_qs[A] = qs_mean(run_slr_gain, A)
    slr_mc[A] = mc_population(run_slr_gain, A)

# ==================================================================
# FIGURE  2 rows x 3 cols
# ==================================================================
print('\nPlotting ...')

fig, axes = plt.subplots(
    2, 3,
    figsize=(7.2, 4.6),
    gridspec_kw=dict(
        hspace=0.12,       # tight vertical gap
        wspace=0.08,       # tight horizontal gap
        left=0.10, right=0.985,
        top=0.87,  bottom=0.13,
    )
)
fig.patch.set_facecolor('white')

COL_TITLES = ['(a)', '(b)', '(c)']

# Row definitions
rows = [
    dict(mc=atm_mc, qs=atm_qs, nom=prob_atm_nom,
         S=S_atm, DR=DR_atm,
         shade=(-DR_atm, 0.0), vlines=[0.0, -DR_atm],
         row_label='ATM', panel_row='a'),
    dict(mc=slr_mc, qs=slr_qs, nom=prob_slr_nom,
         S=S_slr, DR=None,
         shade=(-2*HW_SLR, 0.0), vlines=[0.0, -2*HW_SLR],
         row_label='SLR', panel_row='b'),
]

for row_idx, rd in enumerate(rows):
    for col_idx, A_dB in enumerate(A_DB_LIST):
        ax  = axes[row_idx, col_idx]
        mc  = rd['mc'][A_dB]
        mn  = mc.mean(axis=0)
        sd  = mc.std(axis=0)
        qs  = rd['qs'][A_dB]
        nom = rd['nom']

        # +-2 sigma band (lightest)
        ax.fill_between(det_array,
                        np.clip(mn - 2*sd, 0, 1),
                        np.clip(mn + 2*sd, 0, 1),
                        color=C_BAND2, linewidth=0, zorder=1)
        # +-1 sigma band
        ax.fill_between(det_array,
                        np.clip(mn - sd, 0, 1),
                        np.clip(mn + sd, 0, 1),
                        color=C_BAND1, linewidth=0, zorder=2)

        # QS mean (dashed, medium green)
        ax.plot(det_array, qs,
                color=C_MAIN, lw=1, ls='--', alpha=0.75, zorder=3)

        # Population mean (solid, dark green)
        ax.plot(det_array, mn,
                color=C_DARK, lw=1, zorder=4)

        # Nominal (black, thickest)
        ax.plot(det_array, nom,
                color='black', lw=1, zorder=5)

        # Passband shading
        s0, s1 = rd['shade']
        ax.axvspan(s0, s1, color=C_SHADE, alpha=0.1, zorder=0)

        # Vertical dotted lines at transition(s)
        for vx in rd['vlines']:
            ax.axvline(vx, color='black', ls=':', lw=0.7, alpha=0.5, zorder=6)

        # Axes formatting
        ax.set_xlim(-DET_RANGE, DET_RANGE)
        ax.set_ylim(-0.05, 1.18)
        ax.set_yticks([0, 0.5, 1.0])

        # y-axis label only on leftmost column
        if col_idx == 0:
            ax.set_yticklabels(['0', '0.5', '1'], fontsize=9)
            ax.set_ylabel(r'$P(|\uparrow\rangle)$', fontsize=11, labelpad=3)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis='y', length=0)

        # x-axis label only on bottom row
        if row_idx == 1:
            ax.set_xlabel(r'$\Delta$ (MHz)', fontsize=11, labelpad=3)
            ax.tick_params(axis='x', labelsize=9)
        else:
            ax.set_xticklabels([])
            ax.tick_params(axis='x', length=0)

        # Column title on top row only

        if row_idx == 0:
            ax.set_title(COL_TITLES[col_idx],
                         fontsize=12, pad=5, loc='left', fontweight='bold')

        # Panel label  (a)(i), (a)(ii), ... (b)(i), ...
        #roman = ['(i)', '(ii)', '(iii)']
        #label_str = f'({rd["panel_row"]}) {roman[col_idx]}'
        #ax.text(0.03, 0.96, label_str,
        #        transform=ax.transAxes,
        #        fontsize=8, fontweight='bold',
        #        va='top', ha='left')
        ax.text(0.97, 0.96, f'$A_{{\\text{{dB}}}} = {int(A_dB)}$ dB',
        transform=ax.transAxes,
        fontsize=9, va='top', ha='right',
        color='black')
    # Row label on the far left (rotated)
    y_mid = axes[row_idx, 0].get_position().y0 + \
            axes[row_idx, 0].get_position().height / 2
    fig.text(0.01, y_mid, rd['row_label'],
             va='center', ha='center',
             fontsize=12, fontweight='bold', rotation=90)

# ------------------------------------------------------------------
# Shared legend — centred below all panels
# ------------------------------------------------------------------
leg_handles = [
    mlines.Line2D([0], [0], color='black', lw=2.0,
                  label='Nominal'),
    mpatches.Patch(facecolor=C_BAND1, edgecolor='none',
                   label=r'$\pm\sigma$, $\pm 2\sigma$ band'),
    mlines.Line2D([0], [0], color=C_DARK, lw=1.5,
                  label=r'Population mean $\langle P \rangle$'),
    mlines.Line2D([0], [0], color=C_MAIN, lw=1.2, ls='--', alpha=0.85,
                  label=r'QS mean $(P_{-A} + P_{+A})/2$'),
]
fig.legend(
    handles=leg_handles,
    loc='lower center',
    bbox_to_anchor=(0.545, -0.05),
    ncol=4,
    fontsize=12,
    frameon=True,
    edgecolor='#cccccc',
    framealpha=0.97,
    handlelength=1.6,
    columnspacing=0.9,
    handletextpad=0.5,
)

# ------------------------------------------------------------------
# Save
# ------------------------------------------------------------------
out_pdf = './noise_robustness_combined.pdf'
out_png = './noise_robustness_combined.png'
plt.savefig(out_pdf, dpi=250, bbox_inches='tight', facecolor='white')
plt.savefig(out_png, dpi=250, bbox_inches='tight', facecolor='white')
print(f'Saved: {out_pdf}')
print(f'Saved: {out_png}')

print(f'\n--- Caption data ---')
print(f'ATM: S = {S_atm*1e3:.1f} kHz,  Delta_range = {DR_atm*1e3:.0f} kHz')
print(f'SLR: S = {S_slr*1e3:.1f} kHz  (TB={TB_SLR}, EPS={EPS_SLR:.0e})')
print(f'N_MC = {N_MC},  T = 30 us')
