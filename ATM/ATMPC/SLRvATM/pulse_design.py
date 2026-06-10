"""
pulse_design.py
────────────────
Designs three notch pulses and saves them to pulses.npz:

  1. SLR   — Shinnar-Le Roux inverse (dzrf)
  2. GRAPE — Average-GRAPE robust optimisation, warm-started from SLR
  3. ATM   — Adiabatic Tangent pulse with linear frequency sweep

Output: pulses.npz
  slr_om, slr_ph            SLR amplitude [rad/step] and phase [rad]
  grape_u_re, grape_u_im    GRAPE complex pulse [rad/step]
  atm_om, atm_ph            ATM amplitude [rad/step] and phase [rad]
  + metadata

Usage:
  python pulse_design.py
"""

import numpy as np
from scipy.optimize import minimize, brentq
import sigpy.mri.rf as rf
import time

# ══════════════════════════════════════════════════════════════════
#  PARAMETERS  (edit here)
# ══════════════════════════════════════════════════════════════════
RUN_GRAPE       = False     # set False to skip GRAPE (saves ~4 min)

# Shared
OMEGA_MAX_MHZ   = 1.0
T_US            = 30.0
# SLR notch design — two direct knobs:
#   NOTCH_WIDTH_MHZ : target notch full-width at 50% crossing [MHz]
#                     actual width = TB/T_US, within ±1/(2*T_US) of target
#   EPS             : stopband (and passband) ripple floor
#                     nominal P_min inside notch ≈ EPS
#                     smaller EPS → deeper notch but forces larger TB
NOTCH_WIDTH_MHZ = 0.300   # MHz
EPS             = 0.005
N_STEPS         = 512

# GRAPE
DELTA_AMPS  = np.array([-0.20, -0.10, 0.0, +0.10, +0.20])
WEIGHTS     = np.ones(5) / 5
N_FREQ      = 100
LAMBDA_AMP  = 1e3
MAX_ITER    = 300

# ATM  (paper parameterisation, all times in µs, frequencies in MHz)
WD_MAX_MHZ  = 0.6    # omega_D_max / 2pi  [MHz]
TR_US       = 5.0    # rise time   [µs]
TF_US       = 18.0   # fall time   [µs]
TC_US       = T_US - TR_US - TF_US   # derived: 30-5-18 = 7.0 µs
DOM_0       = 0.1    # Omega-dot at t=0      [MHz/µs]
DOM_T       = 0.006  # Omega-dot at t=tau_T  [MHz/µs]
# ══════════════════════════════════════════════════════════════════

assert abs(TR_US + TC_US + TF_US - T_US) < 1e-9, "TR+TC+TF must equal T_US"

dinf             = rf.slr.dinf(EPS, EPS)
# TB (time-bandwidth product) derived directly from the desired notch width:
#   actual notch width = TB / T_US  [MHz]
# TRANS_MHZ is back-calculated from dinf and TB for display only.
TB               = int(round(NOTCH_WIDTH_MHZ * T_US))
if TB % 2 == 0:  TB += 1
NOTCH_ACTUAL_MHZ = TB / T_US                        # true 50%-crossing width
TRANS_MHZ        = NOTCH_ACTUAL_MHZ / (dinf + 1)   # implied transition width (info only)
DT_S             = T_US * 1e-6 / N_STEPS
OMEGA_MAX_RAD    = 2*np.pi * OMEGA_MAX_MHZ * DT_S * 1e6

print("\n" + "="*60)
print("  PULSE DESIGN")
print("="*60)
print(f"  T={T_US} µs,  N_steps={N_STEPS},  dt={DT_S*1e9:.1f} ns")
print(f"  Notch width: target={NOTCH_WIDTH_MHZ*1e3:.0f} kHz  actual={NOTCH_ACTUAL_MHZ*1e3:.0f} kHz  (TB={TB})")
print(f"  EPS={EPS}  (floor ≈ {EPS:.3f})   implied transition ≈ {TRANS_MHZ*1e3:.0f} kHz")

# ══════════════════════════════════════════════════════════════════
#  1. SLR PULSE
# ══════════════════════════════════════════════════════════════════
print("\n[1/3] SLR")
pulse_slr = rf.slr.dzrf(N_STEPS, TB, 'inv', 'ls', EPS, EPS)
slr_om    = np.abs(pulse_slr)
slr_ph    = np.angle(pulse_slr)
print(f"  Peak = {slr_om.max()/(2*np.pi*DT_S*1e6):.4f} MHz  ✓")

# ══════════════════════════════════════════════════════════════════
#  2. ATM PULSE  (analytic, paper formula)
#
#  Rabi amplitude (paper Eq. 4, all quantities in µs and MHz):
#    Rise: Omega(t) = (DOM_0 / beta_r) * tan(beta_r * t)
#    Flat: Omega(t) = OMEGA_MAX_MHZ
#    Fall: Omega(t) = -(DOM_T / beta_f) * tan(beta_f * (t - T_US))
#
#  beta_r, beta_f solved from continuity at segment boundaries:
#    DOM_0 / beta_r * tan(beta_r * TR_US) = OMEGA_MAX_MHZ
#    DOM_T / beta_f * tan(beta_f * TF_US) = OMEGA_MAX_MHZ
#
#  Accumulated drive phase (all in µs and MHz):
#    Rise:    phi_D(t) = WD * t
#    Flat:    phi_D(t) = WD*TR + WD*u - WD*u^2/(2*TC),  u = t-TR
#    Fall:    phi_D(t) = WD*(TR + TC/2)   [constant]
#  where WD = WD_MAX_MHZ * 2*pi  [rad/µs]
# ══════════════════════════════════════════════════════════════════
print("\n[2/3] ATM")

# Solve for beta_r, beta_f  [units: /µs]
def _eq_r(b): return DOM_0 / b * np.tan(b * TR_US) - OMEGA_MAX_MHZ
def _eq_f(b): return DOM_T / b * np.tan(b * TF_US) - OMEGA_MAX_MHZ
beta_r = brentq(_eq_r, 1e-9, np.pi/(2*TR_US) - 1e-9)
beta_f = brentq(_eq_f, 1e-9, np.pi/(2*TF_US) - 1e-9)
print(f"  beta_r = {beta_r:.6f} /µs  (beta_r*tau_r = {beta_r*TR_US:.4f} rad)")
print(f"  beta_f = {beta_f:.6f} /µs  (beta_f*tau_f = {beta_f*TF_US:.4f} rad)")

# Step midpoints in µs
t_mid_us   = (np.arange(N_STEPS) + 0.5) * DT_S * 1e6
WD_rad_us  = WD_MAX_MHZ * 2 * np.pi   # rad/µs

atm_om_mhz = np.zeros(N_STEPS)   # Omega [MHz]
atm_ph     = np.zeros(N_STEPS)   # accumulated phase [rad]

for k, tk in enumerate(t_mid_us):

    # ── Rabi amplitude (paper formula, units: /µs for beta, µs for t, MHz for Omega)
    if tk < TR_US:
        atm_om_mhz[k] = (DOM_0 / beta_r) * np.tan(beta_r * tk)
    elif tk < TR_US + TC_US:
        atm_om_mhz[k] = OMEGA_MAX_MHZ
    else:
        atm_om_mhz[k] = -(DOM_T / beta_f) * np.tan(beta_f * (tk - T_US))

    # ── Accumulated drive phase [rad]
    if tk < TR_US:
        atm_ph[k] = WD_rad_us * tk
    elif tk < TR_US + TC_US:
        u = tk - TR_US
        atm_ph[k] = WD_rad_us*TR_US + WD_rad_us*u - WD_rad_us*u**2/(2*TC_US)
    else:
        atm_ph[k] = WD_rad_us * (TR_US + TC_US/2)

# Convert MHz -> rad/step
atm_om = atm_om_mhz * (2*np.pi * DT_S * 1e6)

# Diagnostics
atm_peak = atm_om_mhz.max()
print(f"  Peak Omega = {atm_peak:.4f} MHz")
print(f"  phi_D range: [{atm_ph.min():.2f}, {atm_ph.max():.2f}] rad")
# Boundary continuity check
i_r = int(TR_US / (DT_S*1e6))
i_c = int((TR_US+TC_US) / (DT_S*1e6))
print(f"  Boundary tau_r:    {atm_om_mhz[i_r-1]:.4f} -> {atm_om_mhz[i_r]:.4f} MHz  (expect {OMEGA_MAX_MHZ})")
print(f"  Boundary tau_r+tc: {atm_om_mhz[i_c-1]:.4f} -> {atm_om_mhz[i_c]:.4f} MHz  (expect {OMEGA_MAX_MHZ})")

# ══════════════════════════════════════════════════════════════════
#  3. GRAPE PULSE
# ══════════════════════════════════════════════════════════════════
if RUN_GRAPE:
    print("\n[3/3] GRAPE")

    hw_g   = DELTA_RANGE_MHZ / 2
    span_g = hw_g + 5*TRANS_MHZ
    f_g    = np.linspace(-span_g, span_g, N_FREQ)
    dn_g   = 2*np.pi * f_g * DT_S * 1e6

    def _sig(x, w): return 1/(1+np.exp(-x/w))
    P_target = 1 - (_sig( f_g-(-hw_g-TRANS_MHZ/2), TRANS_MHZ*0.3) *
                    _sig(-(f_g-( hw_g+TRANS_MHZ/2)), TRANS_MHZ*0.3))

    def bloch_fwd(u_re, u_im, dn, scale=1.0):
        F   = len(dn)
        psi = np.zeros((N_STEPS+1, F, 2), dtype=complex)
        psi[0, :, 0] = 1.0
        for k in range(N_STEPS):
            nx=scale*u_re[k]; ny=scale*u_im[k]; nz=dn
            th=np.sqrt(nx**2+ny**2+nz**2)
            c=np.where(th>1e-14,np.cos(th/2),1.0)
            s=np.where(th>1e-14,np.sin(th/2)/np.where(th>1e-14,th,1.0),0.0)
            p0=psi[k,:,0].copy(); p1=psi[k,:,1].copy()
            psi[k+1,:,0]=(c-1j*s*nz)*p0+(-1j*s*(nx-1j*ny))*p1
            psi[k+1,:,1]=(-1j*s*(nx+1j*ny))*p0+(c+1j*s*nz)*p1
        return np.clip(np.abs(psi[N_STEPS,:,0])**2,0.,1.), psi

    def grape_single(u_re, u_im, dn, scale=1.0):
        F=len(dn); P,psi=bloch_fwd(u_re,u_im,dn,scale)
        alpha=psi[N_STEPS,:,0]; resid=P-P_target; cost=np.mean(resid**2)
        lam=np.zeros((F,2),dtype=complex); lam[:,0]=1.0
        coeff=2.0*resid*np.conj(alpha)/F
        gre=np.zeros(N_STEPS); gim=np.zeros(N_STEPS)
        for k in range(N_STEPS-1,-1,-1):
            nx=scale*u_re[k]; ny=scale*u_im[k]; nz=dn
            th=np.sqrt(nx**2+ny**2+nz**2); th2=np.where(th>1e-14,th**2,1.0)
            c=np.where(th>1e-14,np.cos(th/2),1.0)
            s=np.where(th>1e-14,np.sin(th/2)/np.where(th>1e-14,th,1.0),0.0)
            pk=psi[k]; dc_nx=-s*nx/2; ds_nx=(c/2-s)*nx/th2
            dc_ny=-s*ny/2; ds_ny=(c/2-s)*ny/th2
            M0x=(dc_nx-1j*ds_nx*nz)*pk[:,0]+(-1j*(ds_nx*(nx-1j*ny)+s))*pk[:,1]
            M1x=(-1j*(ds_nx*(nx+1j*ny)+s))*pk[:,0]+(dc_nx+1j*ds_nx*nz)*pk[:,1]
            M0y=(dc_ny-1j*ds_ny*nz)*pk[:,0]+(-1j*ds_ny*(nx-1j*ny)-s)*pk[:,1]
            M1y=(-1j*ds_ny*(nx+1j*ny)+s)*pk[:,0]+(dc_ny+1j*ds_ny*nz)*pk[:,1]
            gre[k]=np.real(np.sum(coeff*(np.conj(lam[:,0])*M0x+np.conj(lam[:,1])*M1x)))*scale
            gim[k]=np.real(np.sum(coeff*(np.conj(lam[:,0])*M0y+np.conj(lam[:,1])*M1y)))*scale
            p0=lam[:,0].copy(); p1=lam[:,1].copy()
            lam[:,0]=(c+1j*s*nz)*p0+(1j*s*(nx-1j*ny))*p1
            lam[:,1]=(1j*s*(nx+1j*ny))*p0+(c-1j*s*nz)*p1
        return cost,gre,gim

    def cost_and_grad(x):
        u_re=x[:N_STEPS]; u_im=x[N_STEPS:]
        tc=0.; tre=np.zeros(N_STEPS); tim=np.zeros(N_STEPS)
        for w,d in zip(WEIGHTS,DELTA_AMPS):
            c,gr,gi=grape_single(u_re,u_im,dn_g,1.+d)
            tc+=w*c; tre+=w*gr; tim+=w*gi
        amp=np.sqrt(u_re**2+u_im**2); over=np.maximum(0.,amp-OMEGA_MAX_RAD)
        safe=np.where(amp>1e-14,amp,1.)
        tc+=LAMBDA_AMP*np.sum(over**2)
        tre+=np.where(over>0,2*LAMBDA_AMP*over*u_re/safe,0.)
        tim+=np.where(over>0,2*LAMBDA_AMP*over*u_im/safe,0.)
        return tc, np.concatenate([tre,tim])

    x0 = np.concatenate([slr_om*np.cos(slr_ph), slr_om*np.sin(slr_ph)])
    print(f"  Warm start: SLR,  max_iter={MAX_ITER} ...", flush=True)
    t0 = time.time()
    result = minimize(cost_and_grad, x0, method='L-BFGS-B', jac=True,
                      options={'maxiter':MAX_ITER,'ftol':1e-15,'gtol':1e-8,'disp':False})
    dt_opt = time.time() - t0
    grape_u_re = result.x[:N_STEPS]
    grape_u_im = result.x[N_STEPS:]
    grape_peak = np.sqrt(grape_u_re**2+grape_u_im**2).max()/(2*np.pi*DT_S*1e6)
    print(f"  Done: {dt_opt:.1f}s,  {result.nit} iters,  cost={result.fun:.6f}")
    print(f"  Peak = {grape_peak:.4f} MHz")
    grape_iters = result.nit
    grape_cost  = result.fun
else:
    print("\n[3/3] GRAPE  (skipped — RUN_GRAPE=False)")
    # Store zeros so noise_sim.py can detect GRAPE was not run (do NOT store SLR
    # here, as that would silently run SLR twice if grape arrays are used without
    # checking RUN_GRAPE).
    grape_u_re  = np.zeros(N_STEPS)
    grape_u_im  = np.zeros(N_STEPS)
    grape_iters = 0
    grape_cost  = np.nan

# ══════════════════════════════════════════════════════════════════
#  SAVE
# ══════════════════════════════════════════════════════════════════
np.savez('pulses.npz',
         slr_om=slr_om,           slr_ph=slr_ph,
         grape_u_re=grape_u_re,   grape_u_im=grape_u_im,
         atm_om=atm_om,           atm_ph=atm_ph,
         N_STEPS=N_STEPS,         TB=TB,
         DT_S=DT_S,               T_US=T_US,
         OMEGA_MAX_MHZ=OMEGA_MAX_MHZ,
         NOTCH_WIDTH_MHZ=NOTCH_WIDTH_MHZ,
         NOTCH_ACTUAL_MHZ=NOTCH_ACTUAL_MHZ,
         TRANS_MHZ=TRANS_MHZ,        EPS=EPS,
         WD_MAX_MHZ=WD_MAX_MHZ,
         TR_US=TR_US,             TC_US=TC_US,   TF_US=TF_US,
         DOM_0=DOM_0,             DOM_T=DOM_T,
         BETA_R=beta_r,           BETA_F=beta_f,
         RUN_GRAPE=RUN_GRAPE,
         GRAPE_DELTA_AMPS=DELTA_AMPS,
         GRAPE_ITERS=grape_iters,  GRAPE_COST=grape_cost)

label = 'SLR + GRAPE + ATM' if RUN_GRAPE else 'SLR + ATM  (GRAPE skipped)'
print(f"\nSaved: pulses.npz  ({label})")
print("Next:  python noise_sim.py")