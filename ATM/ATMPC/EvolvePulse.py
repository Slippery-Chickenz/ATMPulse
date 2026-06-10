import numpy as np
import numpy.typing as npt

import matplotlib.pyplot as plt

from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec

from scipy.optimize import root_scalar
from scipy.linalg import expm

from ATMPulse import ATMPulse

class EvolvePulse:

    def __init__(self, inputPulse: ATMPulse, detuningLowRes: float = 0.1, detuningHighRes: float = 0.001, sysTolerance: float = 0.01):
        """
        Initialize the EvolvePulse class.
        :param inputPulse: An instance of ATMPulse containing the pulse data.
        :param detuningLowRes: The step size for low resolution detuning.
        :param detuningHighRes: The step size for high resolution detuning.
        :param sysTolerance: The tolerance level for system calculations.
        """

        self.inputPulse = inputPulse
        self.detuningLowRes = detuningLowRes
        self.detuningHighRes = detuningHighRes
        self.sysTolerance = sysTolerance
        

        self.detuningRange = self.inputPulse.freqMax * 1.5  # Range of detuning
        self.detuningHighResRange = 0.1 # High resolution range

        # Low resolution: from -detuningRange to -detuningHighResRange, and detuningHighResRange to detuningRange
        self.detuningLowResArray = np.arange(-self.detuningRange, -self.detuningHighResRange, self.detuningLowRes)

        # High resolution: from -detuningHighResRange to detuningHighResRange
        self.detuningHighResArray = np.arange(-self.detuningHighResRange, self.detuningHighResRange, self.detuningHighRes)

        self.detuningArray = np.concatenate((self.detuningLowResArray, self.detuningHighResArray, -self.detuningLowResArray[::-1]))


        self.probRight: npt.NDArray[np.floating] = np.zeros(len(self.detuningArray))
        self.probLeft: npt.NDArray[np.floating] = np.zeros(len(self.detuningArray))

        self.evolve()
        self.sysRange = self.rangeFinder()
        self.sysRipple = self.rippleSize()
        self.sysSensitivity1 = self.sensitivityCalc1()
        self.sysSensitivity2 = self.sensitivityCalc2()
        return
    
    def evolve(self) -> None:
        # Define Pauli matrices
        sigmaX = np.array([[0,1],[1,0]])
        sigmaY = np.array([[0,-1j],[1j,0]])
        sigmaZ = np.array([[1,0],[0,-1]])

        upZ = np.array([1, 0], dtype=complex) 
        downZ = np.array([0, 1], dtype=complex)


        for j ,f in enumerate(self.detuningArray):
            # Create Hamiltonians for the ATM wave
            hamRight = np.zeros((2, 2, len(self.inputPulse.amplitudeData)), dtype=complex)
            hamLeft = np.zeros((2, 2, len(self.inputPulse.amplitudeData)), dtype=complex)
            hamRight = -np.pi * (self.inputPulse.pulseDataRightReal[np.newaxis, np.newaxis, :] * -sigmaX[:, :, np.newaxis] + 
                                self.inputPulse.pulseDataRightImag[np.newaxis, np.newaxis, :] * sigmaY[:, :, np.newaxis] + 
                                f * sigmaZ[:, :, np.newaxis])
            hamLeft = -np.pi * (self.inputPulse.pulseDataLeftReal[np.newaxis, np.newaxis, :] * -sigmaX[:, :, np.newaxis] + 
                                self.inputPulse.pulseDataLeftImag[np.newaxis, np.newaxis, :] * sigmaY[:, :, np.newaxis] + 
                                f * sigmaZ[:, :, np.newaxis])
                
            # Evolve Spin with ATM Wave

            psiRight = np.zeros((2, len(self.inputPulse.amplitudeData)), dtype=complex)
            psiLeft = np.zeros((2, len(self.inputPulse.amplitudeData)), dtype=complex)
            psiRight[:, 0] = downZ
            psiLeft[:, 0] = downZ

        
            for i in range(1, len(self.inputPulse.amplitudeData)):
                psiRight[:, i] = expm(-1j * hamRight[:, :, i-1] * self.inputPulse.dt) @ psiRight[:, i-1]
                psiLeft[:, i] = expm(-1j * hamLeft[:, :, i-1] * self.inputPulse.dt) @ psiLeft[:, i-1]

        
            finalPsiRight = psiRight[:, -1]
            finalPsiLeft = psiLeft[:, -1]

            self.probRight[j] = np.abs(np.vdot(upZ, finalPsiRight))**2
            self.probLeft[j] = np.abs(np.vdot(upZ, finalPsiLeft))**2

        return
    
    # ===== Result Calculations ======

    # ----- Finds the total system range -----
    def rangeFinder(self) -> float:
        try:
            idx = np.where(self.probRight > (1 - self.sysTolerance))[0]
            if idx.size == 0:
                return np.nan
            return (np.abs(self.detuningArray[idx[0]])) * 2
        except Exception:
            return np.nan

    # ----- Finds the total system ripple -----
    def rippleSize(self) -> float:
        try:
            idx = np.where(self.probRight > (1 - self.sysTolerance))[0]
            if idx.size == 0:
                return np.nan
            return (1 - np.min(self.probRight[idx[0]:idx[-1]])) * 100
        except Exception:
            return np.nan

    # ----- Finds the sensitivity of the system using mask -----
    def sensitivityCalc1(self) -> float:
        try:
            idx1_candidates = np.where(self.probRight > (1 - self.sysTolerance))[0]
            if idx1_candidates.size == 0:
                return np.nan
            idx1 = idx1_candidates[-1]

            idx2_candidates = np.where(self.probRight[idx1:-1] < self.sysTolerance)[0]
            if idx2_candidates.size == 0:
                return np.nan
            idx2 = idx2_candidates[0] + idx1

            return 1 / (np.abs(self.detuningArray[idx1]) + self.detuningArray[idx2])
        except Exception:
            return np.nan

    # ----- Finds the sensitivity of the system using max gradient -----
    def sensitivityCalc2(self) -> float:
        try:
            gradient = np.gradient(self.probRight, self.detuningArray)
            if gradient.size == 0:
                return np.nan
            return np.max(np.abs(gradient))
        except Exception:
            return np.nan
    
    def printSystemInfo(self) -> None:
        """
        Print the system information including range, ripple, and sensitivities.
        """
        print(f"System Range: {self.sysRange:.4f} MHz")
        print(f"System Ripple: {self.sysRipple:.4f} %")
        print(f"System Sensitivity (Method 1): {self.sysSensitivity1:.4f} MHz^-1")
        print(f"System Sensitivity (Method 2): {self.sysSensitivity2:.4f} THz/s")
        return


    def plotEvolvedPulse(self) -> None:
        """
        Plot the evolved pulse probabilities for right and left detuning using GridSpec.
        Main plot on the left, two smaller zoom plots stacked on the right.
        Includes range line and ripple size line.
        """
        fig = plt.figure(figsize=(10, 6))
        gs = gridspec.GridSpec(1, 2, width_ratios=[2, 1], wspace=0.3)  # 1 row, 2 columns

        # ================= Main Plot =================
        ax_main = fig.add_subplot(gs[0, 0])
        ax_main.plot(self.detuningArray, self.probRight, label='Right Detuning', color='firebrick')
        ax_main.plot(self.detuningArray, self.probLeft, label='Left Detuning', color='royalblue')
        ax_main.plot(self.detuningArray, np.full_like(self.detuningArray, (1 - self.sysTolerance)), 'k--', label='Tolerance Level')
        ax_main.plot(self.detuningArray, np.full_like(self.detuningArray, self.sysTolerance), 'k--')
        
        # --- Add range line slightly above main data ---
        ax_main.axvspan(self.detuningArray[np.where(self.probRight > (1 - self.sysTolerance))[0][0]],
                        self.detuningArray[np.where(self.probLeft > (1 - self.sysTolerance))[0][-1]],
                        color='grey', alpha=0.3, label=f"System Range: {self.sysRange:.1f} MHz")

        ax_main.set_title('Evolved Pulse Probabilities', fontsize=16)
        ax_main.set_ylabel('Probability', fontsize=12)
        ax_main.set_xlabel('Detuning (MHz)', fontsize=12)
        ax_main.legend(fontsize=8)
        ax_main.grid(True)

        # ================= Subplots on Right =================
        gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1, 1], hspace=0.3)

        # ---------------- Ripple Zoom ----------------
        idx_ripple = np.where(self.probRight > (1 - self.sysTolerance))[0]
        x1_r, x2_r = self.detuningArray[idx_ripple[0]], self.detuningArray[idx_ripple[-1]]
        y1_r, y2_r = np.min(self.probRight[idx_ripple[0]:idx_ripple[-1]])-0.02, 1.02

        rect_r = patches.Rectangle((x1_r, y1_r), x2_r-x1_r, y2_r-y1_r,
                                linewidth=1, edgecolor='grey', facecolor='none')
        ax_main.add_patch(rect_r)

        ax_ripple = fig.add_subplot(gs_right[0])
        ax_ripple.plot(self.detuningArray, self.probRight, color='firebrick')
        ax_ripple.plot(self.detuningArray, self.probLeft, color='royalblue')
        ax_ripple.plot(self.detuningArray, np.full_like(self.detuningArray, (1 - self.sysTolerance)), 'k--')


        ax_ripple.set_xlim(x1_r, x2_r)
        ax_ripple.set_ylim(y1_r, y2_r)
        ax_ripple.set_title('Ripple Region', fontsize=12)
        ax_ripple.grid(True)

        # ---------------- Sensitivity Zoom ----------------
        idx1 = np.where(self.probRight > (1 - self.sysTolerance))[0][-1]
        idx2 = np.where(self.probRight[idx1:-1] < (self.sysTolerance))[0][0] + idx1
        x1_s, x2_s = self.detuningArray[idx1] - 0.05, self.detuningArray[idx2] + 0.05
        y1_s, y2_s = -0.02, 1.02

        rect_s = patches.Rectangle((x1_s, y1_s), x2_s-x1_s, y2_s-y1_s,
                                linewidth=1, edgecolor='grey', facecolor='none')
        ax_main.add_patch(rect_s)

        ax_sens = fig.add_subplot(gs_right[1])
        ax_sens.plot(self.detuningArray, self.probRight, color='firebrick', label='Prob Right')
        ax_sens.plot(self.detuningArray, self.probLeft, color='royalblue', label='Prob Left')
        ax_sens.set_xlim(x1_s, x2_s)
        ax_sens.set_ylim(y1_s, y2_s)
        ax_sens.set_title('Sensitivity Region', fontsize=12)
        ax_sens.grid(True)
        ax_sens.set_ylabel('Probability')

        # ---------------- Secondary Axis for Gradient ----------------
        ax_grad = ax_sens.twinx()  # create secondary y-axis
        gradient = np.abs(np.gradient(self.probRight, self.detuningArray))
        ax_grad.axvspan(self.detuningArray[idx1],
                        self.detuningArray[idx2],
                        color='grey', alpha=0.3, label=f"System Sensitivity (Method 1): {self.sysSensitivity1:.1f} MHz^-1")
        ax_grad.plot(self.detuningArray, gradient, color='grey', linestyle='--', 
             label=f"System Sensitivity (Method 2): {self.sysSensitivity2:.1f} MHz^-1")
        ax_grad.set_ylabel('Gradient (THz/s)', color='grey')
        ax_grad.tick_params(axis='y', labelcolor='grey')

        ax_grad.legend(fontsize=6)
    

        plt.show()
        return

