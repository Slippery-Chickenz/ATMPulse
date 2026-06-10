import numpy as np
import numpy.typing as npt
import pandas as pd
import pickle

import matplotlib.pyplot as plt

from scipy.optimize import root_scalar
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from matplotlib.patches import Rectangle
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches



class ATMPulse:

    def __init__(self, pulseLen: float, riseLen: float, fallLen: float, 
                       ampMax: float, freqMax: float,
                       riseGrad: float, fallGrad: float, 
                       riseFunc, fallFunc):

        self.pulseLen: float = pulseLen
        self.riseLen: float = riseLen
        self.fallLen: float = fallLen
        self.midLen: float = max(0.0, self.pulseLen - self.riseLen - self.fallLen)

        # Modulation Maxima
        self.ampMax: float = ampMax
        self.freqMax: float = freqMax

        # Rising and falling slopes (avoid division by zero)
        self.riseGrad: float = (self.ampMax / self.riseLen * riseGrad) if self.riseLen > 0 else 0.0
        self.fallGrad: float = (self.ampMax / self.fallLen * fallGrad) if self.fallLen > 0 else 0.0
        #self.riseGrad: float = (riseGrad)
        #self.fallGrad: float = (fallGrad)
        self.riseB: float = 0.0
        self.fallB: float = 0.0

        # Functions
        def InvFunc(func):
            if func is np.sinh:
                return np.arcsinh
            elif func is np.tan:
                return np.arctan
            else:
                raise ValueError("Unsupported function")
        self.riseFunc = riseFunc
        self.riseInvFunc = InvFunc(riseFunc)
        self.fallFunc = fallFunc
        self.fallInvFunc = InvFunc(fallFunc)

        self.dt: float = 1 / (100 * np.pi * self.freqMax) if self.freqMax > 0 else 1e-6

        self.createPulse()
        return
    
    # ----------------- STATIC MATH HELPERS -----------------
    @staticmethod
    def equation(b, A, t, d0, func):
        if d0 == 0:
            return np.inf  # or 0, depending on desired self.fallBack
        return b - func(A*b/d0) / t

    @staticmethod
    def solveB(A, t, d0, func):
        if d0 == 0 or t == 0:
            return None  # no solution possible
        upB = 15
        lowB = 1e-10

        lowF = ATMPulse.equation(lowB, A, t, d0, func)
        highF = ATMPulse.equation(upB, A, t, d0, func)

        if np.isnan(lowF) or np.isnan(highF):
            return None
        if lowF * highF > 0:
            return None

        sol = root_scalar(ATMPulse.equation, args=(A, t, d0, func),
                        bracket=(lowB, upB), method='brentq')
        return sol.root if sol.converged else None

    @staticmethod
    def solveA(b, d0):
        return d0 / b

    def createPulse(self) -> None:

        # Time arrays
        riseTimeArray = np.arange(0, self.riseLen, self.dt) if self.riseLen > 0 else np.array([])
        midTimeArray  = np.arange(0, self.midLen, self.dt) if self.midLen > 0 else np.array([])
        fallTimeArray = np.arange(0, self.fallLen, self.dt) if self.fallLen > 0 else np.array([])

        # === AM Frame ===
        if self.riseLen > 0:
            self.riseB = ATMPulse.solveB(self.ampMax, self.riseLen, self.riseGrad, self.riseInvFunc)
            riseA = ATMPulse.solveA(self.riseB, self.riseGrad) if self.riseB else 0
            self.amplitudeRise = riseA * self.riseFunc(self.riseB * riseTimeArray)
        else:
            self.amplitudeRise = np.array([])

        midArray = np.full_like(midTimeArray, self.ampMax)

        if self.fallLen > 0:
            self.fallB = ATMPulse.solveB(self.ampMax, self.fallLen, self.fallGrad, self.fallInvFunc)
            fallA = ATMPulse.solveA(self.fallB, self.fallGrad) if self.fallB else 0
            self.amplitudeFall = fallA * self.fallFunc(self.fallB * fallTimeArray)[::-1]
        else:
            self.amplitudeFall = np.array([])

        self.amplitudeData = np.concatenate([self.amplitudeRise, midArray, self.amplitudeFall])

        # === FM Frame ===
        highArray  = np.full_like(riseTimeArray, self.freqMax)
        changeArray = (- self.freqMax / self.midLen * midTimeArray + self.freqMax) if self.midLen > 0 else np.array([])
        lowArray   = np.zeros_like(fallTimeArray)

        self.frequencyDataRight = np.concatenate([highArray, changeArray, lowArray])
        self.frequencyDataLeft  = -self.frequencyDataRight

        # === Combine FM + AM ===
        if len(self.frequencyDataRight) == 0 or len(self.amplitudeData) == 0:
            # Handle trivial zero-length pulse
            self.pulseDataRightReal = self.pulseDataRightImag = np.array([])
            self.pulseDataLeftReal  = self.pulseDataLeftImag  = np.array([])
            return

        frequencyIntegralRight = np.cumsum(self.frequencyDataRight) * self.dt
        frequencyIntegralLeft  = np.cumsum(self.frequencyDataLeft) * self.dt

        frequencyIntegralRight -= frequencyIntegralRight[-1]
        frequencyIntegralLeft  -= frequencyIntegralLeft[-1]

        pulseDataRight = self.amplitudeData * np.exp(-2j * np.pi * frequencyIntegralRight)
        pulseDataLeft  = self.amplitudeData * np.exp(-2j * np.pi * frequencyIntegralLeft)

        self.pulseDataRightReal = np.real(pulseDataRight)
        self.pulseDataRightImag = np.imag(pulseDataRight)
        self.pulseDataLeftReal  = np.real(pulseDataLeft)
        self.pulseDataLeftImag  = np.imag(pulseDataLeft)

        return


    def plotPulse(self) -> None:

        timeAxis = np.linspace(0, self.pulseLen, len(self.amplitudeData), endpoint=False)

        fig, axs = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

        # --- FM Frame ---
        axs[0].plot(timeAxis, self.frequencyDataRight, lw=2, color='firebrick')
        axs[0].plot(timeAxis, self.frequencyDataLeft, lw=2, color='royalblue')
        axs[0].set_title('FM Frame')
        axs[0].set_ylabel('Field Oscillating Frequency (MHz)')
        axs[0].legend(['Positive', 'Negative'])
        axs[0].grid(True)

        # --- ATM Positive Waveform ---
        axs[1].plot(timeAxis, self.pulseDataRightReal, lw=2, color='firebrick')
        axs[1].plot(timeAxis, self.pulseDataRightImag, lw=2, color='firebrick', alpha=0.5)
        axs[1].plot(timeAxis, self.amplitudeData, lw=1, ls='--', color='gray')
        axs[1].set_title('ATM Right Waveform')
        axs[1].set_ylabel('Rabi Frequency (MHz)')
        axs[1].legend(['Real', 'Imaginary', 'AM Frame'])
        axs[1].grid(True)

        # --- ATM Negative Waveform ---
        axs[2].plot(timeAxis, self.pulseDataLeftReal, lw=2, color='royalblue')
        axs[2].plot(timeAxis, self.pulseDataLeftImag, lw=2, color='royalblue', alpha=0.5)
        axs[2].plot(timeAxis, self.amplitudeData, lw=1, ls='--', color='gray')
        axs[2].set_title('ATM Left Waveform')
        axs[2].set_ylabel('Rabi Frequency (MHz)')
        axs[2].set_xlabel('Time (us)')
        axs[2].legend(['Real', 'Imaginary', 'AM Frame'])
        axs[2].grid(True)

        plt.tight_layout()
        plt.show()

        return
    

    @staticmethod
    def infoTab() -> None:
        annotation_color = 'black'
        annotation_lw = 1
        annotation_fontsize = 16
        pulseLen = 90
        riseLen = 15
        fallLen = 45
        ampMax = 1
        freqMax = 0.6
        riseGrad = 0.5
        fallGrad = 0.6
        riseFunc = np.tan
        fallFunc = np.tan
        rise_col = '#f6c444'
        mid_col  = '#c63362'
        fall_col = '#4286de'
        # --- create boolean masks for the three time regions ---


        # Main reference pulse
        infopulse = ATMPulse(pulseLen, riseLen, fallLen, ampMax, freqMax,
                             riseGrad, fallGrad, riseFunc, fallFunc)
        timeAxis = np.linspace(0, infopulse.pulseLen, len(infopulse.amplitudeData), endpoint=False)

        # Two subplots: top = schematic AM with annotations, bottom = frequency frame
        # --- Create figure with custom height ratios (3:1) ---
        
        fig = plt.figure(figsize=(6.75, 8))
        gs1 = gridspec.GridSpec(2, 1, height_ratios=[2, 1])
        ax = fig.add_subplot(gs1[0])
        # ==========================
        # --- Top: Annotated Info Pulse ---
        # ==========================
        rise_mask = timeAxis < infopulse.riseLen
        mid_mask  = (timeAxis >= infopulse.riseLen) & (timeAxis < (infopulse.riseLen + infopulse.midLen))
        fall_mask = timeAxis >= (infopulse.riseLen + infopulse.midLen)
        ax.plot(timeAxis, infopulse.amplitudeData, lw=1, color='black', alpha =0.9, ls="--")
        ax.plot(timeAxis[rise_mask],  infopulse.pulseDataRightReal[rise_mask],  color=rise_col, lw=2, alpha=0.4)
        ax.plot(timeAxis[mid_mask],   infopulse.pulseDataRightReal[mid_mask],   color=mid_col,  lw=2, alpha=0.4)
        ax.plot(timeAxis[fall_mask],  infopulse.pulseDataRightReal[fall_mask],  color=fall_col, lw=2, alpha=0.4)

        
        #ax.plot(timeAxis, infopulse.pulseDataLeftReal, lw=2, color='royalblue', alpha=0.2, ls="--")

        # --- Gradients to plot (RISE) ---
        init_grad = (infopulse.amplitudeData[1] - infopulse.amplitudeData[0]) / (timeAxis[1] - timeAxis[0])
        slopes = [0, init_grad]

        midpoints = []
        for i, slope in enumerate(slopes):
            dx = infopulse.riseLen * 0.8 / np.sqrt(1 + slope**2)
            dy = slope * dx
            if i == 1:
                ax.plot([0, dx], [0, dy], color=annotation_color, lw=annotation_lw, ls=":")
            else:
                ax.plot([0, dx], [0, dy], color=annotation_color, lw=annotation_lw)
            midpoints.append((dx/2, dy/2))
        start, end = midpoints[0], midpoints[1]
        ax.annotate("", xy=end, xytext=start,
            arrowprops=dict(arrowstyle="->", color=annotation_color, lw=annotation_lw, connectionstyle="arc3,rad=0.5"))
        ax.text((start[0]+end[0])/2 + 6.7, (start[1]+end[1])/2 - 0.075,
                r'$\dot{\Omega}(0)$', ha="center", va="bottom", fontsize=annotation_fontsize, color=annotation_color)

        # --- Gradients to plot (FALL) ---
        final_grad = (infopulse.amplitudeData[-1] - infopulse.amplitudeData[-2]) / (timeAxis[-1] - timeAxis[-2])
        slopes = [0, final_grad]
        midpoints = []
        for i, slope in enumerate(slopes):
            dx = infopulse.fallLen * 0.6 / np.sqrt(1 + slope**2)
            dy = slope * dx
            x0, y0 = infopulse.pulseLen, 0
            if i == 1:
                ax.plot([x0, x0 - dx], [y0, y0 - dy], color=annotation_color, lw=annotation_lw, ls=":")
            else:
                ax.plot([x0, x0 - dx], [y0, y0 - dy], color=annotation_color, lw=annotation_lw)
            midpoints.append((x0 - dx/2, y0 - dy/2))
        start, end = midpoints[0], midpoints[1]
        ax.annotate("", xy=end, xytext=start,
            arrowprops=dict(arrowstyle="->", color=annotation_color, lw=annotation_lw, connectionstyle="arc3,rad=-0.5"))
        ax.text((start[0]+end[0])/2 - 7.3, (start[1]+end[1])/2 - 0.075,
                r'$\dot{\Omega}(\tau_T)$', ha="center", va="bottom", fontsize=annotation_fontsize, color=annotation_color)

        # Remove ticks
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel('', fontsize=annotation_fontsize)
        ax.set_ylabel(r'$\Omega_x$', fontsize=annotation_fontsize)
        #ax.set_frame_on(False)
        ax.set_title('(a)',loc='left', fontweight='bold', fontsize=annotation_fontsize)

        # --- Amplitude / Rabi freq arrow ---
        ax.annotate('', xy=(infopulse.pulseLen* - 0.02, infopulse.ampMax),  # arrow tip
                    xytext=(infopulse.pulseLen* - 0.02, 0),                 # arrow base at origin
                    arrowprops=dict(arrowstyle='|-|', color=annotation_color, lw=annotation_lw, mutation_scale=2.5))
        ax.text(infopulse.pulseLen* - 0.08, infopulse.ampMax/2, r'$\Omega^{\max}$',
                va='center', color=annotation_color, rotation=90, fontsize=annotation_fontsize)
        ax.legend([r'$\Omega(t)$'], loc='upper right', fontsize=annotation_fontsize, frameon=True)

        '''
        # --- τ_r, τ_c, τ_f, τ_t arrows ---
        ax.annotate('', xy=(0, -infopulse.ampMax*0.1),
                    xytext=(infopulse.riseLen, -infopulse.ampMax*0.1),
                    arrowprops=dict(arrowstyle='|-|', color=annotation_color, lw=annotation_lw, mutation_scale=2.5))
        ax.text(infopulse.riseLen/2, -infopulse.ampMax*0.2, r'$\tau_r$', ha='center', color=annotation_color, fontsize=annotation_fontsize)

        ax.annotate('', xy=(infopulse.riseLen, -infopulse.ampMax*0.1),
                    xytext=(infopulse.riseLen + infopulse.midLen, -infopulse.ampMax*0.1),
                    arrowprops=dict(arrowstyle='|-|', color=annotation_color, lw=annotation_lw, mutation_scale=2.5))
        ax.text(infopulse.riseLen + infopulse.midLen/2, -infopulse.ampMax*0.2, r'$\tau_c$', ha='center', color=annotation_color, fontsize=annotation_fontsize)

        ax.annotate('', xy=(infopulse.riseLen + infopulse.midLen, -infopulse.ampMax*0.1),
                    xytext=(infopulse.pulseLen, -infopulse.ampMax*0.1),
                    arrowprops=dict(arrowstyle='|-|', color=annotation_color, lw=annotation_lw, mutation_scale=2.5))
        ax.text(infopulse.riseLen + infopulse.midLen + infopulse.fallLen/2,
                -infopulse.ampMax*0.2, r'$\tau_f$', ha='center', color=annotation_color, fontsize=annotation_fontsize)

        ax.annotate('', xy=(0, -infopulse.ampMax*0.25),
                    xytext=(infopulse.pulseLen, -infopulse.ampMax*0.25),
                    arrowprops=dict(arrowstyle='|-|', color=annotation_color, lw=annotation_lw, mutation_scale=2.5))
        ax.text(infopulse.pulseLen/2, -infopulse.ampMax*0.35, r'$\tau_t$', ha='center', color=annotation_color, fontsize=annotation_fontsize)
        '''
        ax.set_ylim(-infopulse.ampMax*1.1, infopulse.ampMax*1.1)
        ax.set_xlim(-0.1*infopulse.pulseLen, infopulse.pulseLen*1.01)

        # ==========================
        # --- Inset: Imaginary Part ---
        # ==========================
        axImag = inset_axes(
            ax,
            width="38%",
            height="38%",
            loc='lower right',
            borderpad=1.2
        )
        #axImag.plot(timeAxis, infopulse.amplitudeData, lw=1, color='black', alpha=0.8, ls="--")
        axImag.plot(timeAxis[rise_mask],  infopulse.pulseDataRightImag[rise_mask],  color=rise_col, lw=1, alpha=0.4)
        axImag.plot(timeAxis[mid_mask],   infopulse.pulseDataRightImag[mid_mask],   color=mid_col,  lw=1, alpha=0.4)
        axImag.plot(timeAxis[fall_mask],  infopulse.pulseDataRightImag[fall_mask],  color=fall_col, lw=1, alpha=0.4)
        '''
        init_grad = (infopulse.amplitudeData[1] - infopulse.amplitudeData[0]) / (timeAxis[1] - timeAxis[0])
        slopes = [0, init_grad]

        midpoints = []
        for i, slope in enumerate(slopes):
            dx = infopulse.riseLen * 0.8 / np.sqrt(1 + slope**2)
            dy = slope * dx
            if i == 1:
                axImag.plot([0, dx], [0, dy], color=annotation_color, lw=annotation_lw, ls="--")
            else:
                axImag.plot([0, dx], [0, dy], color=annotation_color, lw=annotation_lw)
            midpoints.append((dx/2, dy/2))
        start, end = midpoints[0], midpoints[1]
        axImag.annotate("", xy=end, xytext=start,
            arrowprops=dict(arrowstyle="->", color=annotation_color, lw=annotation_lw, connectionstyle="arc3,rad=0.5"))
        axImag.text((start[0]+end[0])/2 + 6.7, (start[1]+end[1])/2 - 0.075,
                r'$\dot{\Omega}(0)$', ha="center", va="bottom", fontsize=annotation_fontsize, color=annotation_color)

        # --- Gradients to plot (FALL) ---
        final_grad = (infopulse.amplitudeData[-1] - infopulse.amplitudeData[-2]) / (timeAxis[-1] - timeAxis[-2])
        slopes = [0, final_grad]
        midpoints = []
        for i, slope in enumerate(slopes):
            dx = infopulse.fallLen * 0.6 / np.sqrt(1 + slope**2)
            dy = slope * dx
            x0, y0 = infopulse.pulseLen, 0
            if i == 1:
                axImag.plot([x0, x0 - dx], [y0, y0 - dy], color=annotation_color, lw=annotation_lw, ls="--")
            else:
                axImag.plot([x0, x0 - dx], [y0, y0 - dy], color=annotation_color, lw=annotation_lw)
            midpoints.append((x0 - dx/2, y0 - dy/2))
        start, end = midpoints[0], midpoints[1]
        axImag.annotate("", xy=end, xytext=start,
            arrowprops=dict(arrowstyle="->", color=annotation_color, lw=annotation_lw, connectionstyle="arc3,rad=-0.5"))
        axImag.text((start[0]+end[0])/2 - 7.3, (start[1]+end[1])/2 - 0.075,
                r'$\dot{\Omega}(\tau_T)$', ha="center", va="bottom", fontsize=annotation_fontsize, color=annotation_color)
        '''
        # Remove ticks
        axImag.set_xticks([])
        axImag.set_yticks([])
        axImag.set_xlabel('', fontsize=annotation_fontsize)
        axImag.set_ylabel(r'$\Omega_y$', fontsize=annotation_fontsize)
        #ax.set_frame_on(False)
        axImag.set_title('(i)',loc='left', fontweight='bold', fontsize=annotation_fontsize)

        for spine in axImag.spines.values():
            spine.set_linewidth(0.5)
        '''
        # --- Amplitude / Rabi freq arrow ---
        axImag.annotate('', xy=(infopulse.pulseLen* - 0.02, infopulse.ampMax),  # arrow tip
                    xytext=(infopulse.pulseLen* - 0.02, 0),                 # arrow base at origin
                    arrowprops=dict(arrowstyle='|-|', color=annotation_color, lw=annotation_lw, mutation_scale=2.5))
        axImag.text(infopulse.pulseLen* - 0.08, infopulse.ampMax/2, r'$\Omega^{\max}$',
                va='center', color=annotation_color, rotation=90, fontsize=annotation_fontsize)
        axImag.set_ylim(-infopulse.ampMax*1.1, infopulse.ampMax*1.1)
        axImag.set_xlim(-0.1*infopulse.pulseLen, infopulse.pulseLen*1.01)
        '''

        # ==========================
        # --- Inset: Frequency Frame ---
        # ==========================
        ax_inset = fig.add_subplot(gs1[1])

        ax_inset.plot(timeAxis[rise_mask], infopulse.frequencyDataRight[rise_mask], color=rise_col, lw=2)
        ax_inset.plot(timeAxis[mid_mask],  infopulse.frequencyDataRight[mid_mask],  color=mid_col,  lw=2)
        ax_inset.plot(timeAxis[fall_mask], infopulse.frequencyDataRight[fall_mask], color=fall_col, lw=2)
        #ax_inset.plot(timeAxis, infopulse.frequencyDataLeft, lw=2, color='royalblue', label="FM Left", alpha=0.5)
        ax_inset.set_title('(b)', loc='left', fontweight='bold', fontsize=annotation_fontsize)
        ax_inset.set_ylim(-infopulse.freqMax*1.15, infopulse.freqMax*1.15)
        ax_inset.set_xlim(-0.1*infopulse.pulseLen, infopulse.pulseLen*1.01)
        ax_inset.set_xticks([])
        ax_inset.set_yticks([])
        ax_inset.set_xlabel('Time', fontsize=annotation_fontsize, )
        ax_inset.set_ylabel(r'$\omega_D$', fontsize=annotation_fontsize)
        #ax_inset.set_frame_on(False)
        
                # --- Add t_rise, t_mid, t_fall arrows on inset ---

        # t_rise
        ax_inset.annotate('', 
            xy=(0, -infopulse.freqMax * 0.2), xytext=(infopulse.riseLen, -infopulse.freqMax * 0.2),
            arrowprops=dict(arrowstyle='|-|', color=annotation_color, lw=annotation_lw, mutation_scale=2.5))
        ax_inset.text(infopulse.riseLen/2, -infopulse.freqMax * 0.225, r'$\tau_r$', 
                      ha='center', va='top', color=annotation_color, fontsize=annotation_fontsize)

        # t_mid (flat/constant part)
        ax_inset.annotate('', 
            xy=(infopulse.riseLen, -infopulse.freqMax * 0.2), xytext=(infopulse.riseLen + infopulse.midLen, -infopulse.freqMax * 0.2),
            arrowprops=dict(arrowstyle='|-|', color=annotation_color, lw=annotation_lw, mutation_scale=2.5))
        ax_inset.text(infopulse.riseLen + infopulse.midLen/2,  -infopulse.freqMax * 0.225, r'$\tau_c$', 
                      ha='center', va='top', color=annotation_color, fontsize=annotation_fontsize)

        # t_fall
        ax_inset.annotate('', 
            xy=(infopulse.riseLen + infopulse.midLen, -infopulse.freqMax * 0.2), xytext=(infopulse.pulseLen, -infopulse.freqMax * 0.2),
            arrowprops=dict(arrowstyle='|-|', color=annotation_color, lw=annotation_lw, mutation_scale=2.5))
        ax_inset.text(infopulse.riseLen + infopulse.midLen + infopulse.fallLen/2,  -infopulse.freqMax * 0.225, r'$\tau_f$', 
                      ha='center', va='top', color=annotation_color, fontsize=annotation_fontsize)
        
        # t_total
        ax_inset.annotate('', 
            xy=(0, -infopulse.freqMax * 0.65), xytext=(infopulse.pulseLen, -infopulse.freqMax * 0.65),
            arrowprops=dict(arrowstyle='|-|', color=annotation_color, lw=annotation_lw, mutation_scale=2.5))
        ax_inset.text(infopulse.pulseLen/2,  -infopulse.freqMax * 0.7, r'$\tau_T$', 
                      ha='center', va='top', color=annotation_color, fontsize=annotation_fontsize)
        
         # --- Max Freq ---
        ax_inset.annotate('', xy=(-0.02 * infopulse.pulseLen, infopulse.freqMax),  # arrow tip
                    xytext=(-0.02 * infopulse.pulseLen, 0),                 # arrow base at origin
                    arrowprops=dict(arrowstyle='|-|', color=annotation_color, lw=annotation_lw, mutation_scale=2.5))
        ax_inset.text(infopulse.pulseLen*-0.08, infopulse.freqMax/2, r'$\omega^{\max}_D$',
                va='center', color=annotation_color, rotation=90, fontsize=annotation_fontsize)

         # --- Min Freq ---
        #ax_inset.annotate('', xy=(1.01 * infopulse.pulseLen, -infopulse.freqMax),  # arrow tip
                    #xytext=(1.01 * infopulse.pulseLen, 0),                 # arrow base at origin
                    #arrowprops=dict(arrowstyle='->', color='grey', lw=1))
        #ax_inset.text(infopulse.pulseLen*1.02, -infopulse.freqMax/2, r'$-f_{\max}$',
                #va='center', color='grey', rotation=90)

                # --- Vertical dotted lines showing τ_r (end of rise) and τ_f (end of pulse) ---
        #ax_inset.annotate('', 
        #    xy=(infopulse.riseLen, -infopulse.freqMax * 0.15), xytext=(infopulse.riseLen, infopulse.freqMax * 6),
        #    arrowprops=dict(arrowstyle='-', color=annotation_color, lw=annotation_lw, linestyle='dotted', alpha =0.3))
        
        #ax_inset.annotate('', 
        #    xy=(infopulse.riseLen + infopulse.midLen, -infopulse.freqMax * 0.15), xytext=(infopulse.riseLen + infopulse.midLen, infopulse.freqMax * 6),
        #    arrowprops=dict(arrowstyle='-', color=annotation_color, lw=annotation_lw, linestyle='dotted', alpha =0.3))


        plt.tight_layout()
        plt.show()


        # --- Load Data ---
        with open('EvolvedInfoPulseData.pkl', 'rb') as file:
            evol = pickle.load(file)

        annotation_color = "black"
        annotation_fontsize = 16
        annotation_lw = 1

        # ==========================
        # --- Figure Setup ---
        # ==========================
        fig2 = plt.figure()
        gs2 = gridspec.GridSpec(1, 1)
        fig2.subplots_adjust(left=0.1, right=0.95, top=0.95, bottom=0.1)

        # ==========================
        # --- Main Plot: Evolved Pulse Probabilities ---
        # ==========================
        ax_evolve = fig2.add_subplot(gs2[0, 0])
        ax_evolve.plot(evol.detuningArray, evol.probRight, label=r'$\omega_{D}$',
                    color="#4fa87a", lw=2)

        ax_evolve.set_xlabel(r'Detuning', fontsize=annotation_fontsize)
        ax_evolve.set_ylabel('Probability', fontsize=annotation_fontsize)
        ax_evolve.tick_params(axis='both', length=0)
        ax_evolve.set_ylim(-0.01, 1.2)
        ax_evolve.set_xlim(-evol.detuningRange*1.05, evol.detuningRange*1.05)
        ax_evolve.set_yticks([0, 0.5, 1])
        ax_evolve.set_xticks([0])
        ax_evolve.vlines(-evol.detuningRange*0.67, 0.5, 1.1, colors='gray', linestyles='dashed', lw=1, alpha=0.7)
        ax_evolve.hlines(0.5, -evol.detuningRange*1.05, -evol.detuningRange*0.67,
                        colors='gray', linestyles='dashed', lw=1, alpha=0.7)
        ax_evolve.grid(False)
        ax_evolve.set_title('(a)', loc='left', fontweight='bold', fontsize=annotation_fontsize)

        # --- System Range Δ_range ---
        ax_evolve.annotate('', xy=(-evol.detuningRange*0.67, 1.1),
                        xytext=(0*evol.sysRange, 1.1),
                        arrowprops=dict(arrowstyle='|-|', color=annotation_color,
                                        lw=annotation_lw, mutation_scale=2.5))
        ax_evolve.text(-0.65/2*evol.sysRange, 1.15, r'$\Delta_{range}$', va='center', ha='center',
                    color=annotation_color, fontsize=annotation_fontsize)

        # ==========================
        # --- Ripple Zoom Inset (b)
        # ==========================
        idx_ripple = np.where(evol.probRight > (1 - evol.sysTolerance))[0]
        x1_r, x2_r = evol.detuningArray[idx_ripple[0]], evol.detuningArray[idx_ripple[-1]]
        y1_r, y2_r = np.min(evol.probRight[idx_ripple[0]:idx_ripple[-1]]) - 0.005, 1.005

        # Box on main plot
        rect_r = patches.Rectangle((x1_r, y1_r), x2_r - x1_r, y2_r - y1_r + 0.01,
                                linewidth=annotation_lw, edgecolor=annotation_color, facecolor="whitesmoke")
        ax_evolve.add_patch(rect_r)
        ax_evolve.text((x1_r) + 0.1, y2_r + 0.01, "(b)",
                    ha="center", va="bottom", fontsize=annotation_fontsize)

        # Ripple inset in upper-right
        ax_ripple_zoom = inset_axes(ax_evolve, width="37%", height="20%", loc='upper right',
                                    bbox_to_anchor=(-0.025, -0.1, 1, 1),
                                    bbox_transform=ax_evolve.transAxes, borderpad=0.8)
        ax_ripple_zoom.plot(evol.detuningArray, evol.probRight, color="#4fa87a")
        ax_ripple_zoom.axhline(1 - evol.sysTolerance + 0.006, color='k', ls='--')
        ax_ripple_zoom.text((x1_r + x2_r) / 2, 1 - evol.sysTolerance + 0.005, r'%$R_{tol.}$',
                            ha='center', va='top', fontsize=annotation_fontsize, color='k')
        ax_ripple_zoom.set_xlim(x1_r - 0.05, x2_r + 0.05)
        ax_ripple_zoom.set_ylim(y1_r, y2_r)
        ax_ripple_zoom.set_title('(b)', loc='left', fontweight='bold', fontsize=annotation_fontsize)
        ax_ripple_zoom.set_xticks([])
        ax_ripple_zoom.set_yticks([1])
        ax_ripple_zoom.grid(False)

        # Connect inset (b) to main plot
        #mark_inset(ax_evolve, ax_ripple_zoom, loc1=1, loc2=2, fc="none",
        #        ec=annotation_color, lw=annotation_lw)


        # ==========================
        # --- Sensitivity Zoom Inset (c)
        # ==========================
        idx1 = np.where(evol.probRight > (1 - evol.sysTolerance))[0][-1]
        idx2 = np.where(evol.probRight[idx1:] < evol.sysTolerance)[0][0] + idx1
        x1_s, x2_s = evol.detuningArray[idx1] - 0.05, evol.detuningArray[idx2] + 0.05
        y1_s, y2_s = -0.02, 1.02

        # Box on main plot
        rect_s = patches.Rectangle((x1_s, y1_s), x2_s - x1_s, y2_s - y1_s,
                               linewidth=annotation_lw, edgecolor=annotation_color, facecolor='none')
        ax_evolve.add_patch(rect_s)
        ax_evolve.text(x1_s + 0.075, y2_s + 0.01, "(c)",
                    ha="center", va="bottom", fontsize=annotation_fontsize)

        # Sensitivity inset in lower-right
        ax_sens = inset_axes(ax_evolve, width="37%", height="47%", loc='lower right',
                            bbox_to_anchor=(-0.025, 0.1, 1, 1),
                            bbox_transform=ax_evolve.transAxes, borderpad=0.8)
        ax_sens.plot(evol.detuningArray, evol.probRight, color="#4fa87a")
        ax_sens.set_facecolor("white")
        ax_sens.set_xlim(x1_s, x2_s)
        ax_sens.set_ylim(y1_s, y2_s + 0.3)
        ax_sens.set_title('(c)', loc='left', fontweight='bold', fontsize=annotation_fontsize)
        ax_sens.grid(False)

        # Sensitivity arrow annotation
        ax_sens.annotate('', xy=(-1/(2*evol.sysSensitivity1), 1.05),
                        xytext=(1/(2*evol.sysSensitivity1), 1.05),
                        arrowprops=dict(arrowstyle='|-|', color=annotation_color,
                                        lw=annotation_lw, mutation_scale=2.5))
        ax_sens.text(0, 1.2, r'$S$', va='center', ha='center',
                    color=annotation_color, fontsize=annotation_fontsize)

        # Connect inset (c) to main plot
        #mark_inset(ax_evolve, ax_sens, loc1=3, loc2=1, fc="none",
        #        ec=annotation_color, lw=annotation_lw)

        # ==========================
        # --- Common Formatting ---
        # ==========================
        ax_sens.set_yticks([0, 1])
        ax_sens.set_xticks([0])

        plt.show()



