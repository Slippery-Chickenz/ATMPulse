import numpy as np
import matplotlib.pyplot as plt

import matplotlib.axes

class RamseyDummyPulse:

    def __init__(
        self, 
        amplitude: float,
        tau: float,
        tolerance: float,
    ) -> None:

        self.tolerance = tolerance
        self.pulseAmplitude = amplitude * np.pi
        self.tau = tau
        return
    
    def outcomeProb(self, detuning: float) -> float:
        detuning *= np.pi * 2 # Convert from frequency to angular

        chi = np.arcsin(max(min(detuning / self.pulseAmplitude, 1), 0))
        phaseOffset = np.pi / 4
        detuningTau = ((detuning * self.tau) / 2)

        rawResponse = np.power(np.cos(chi + detuningTau - phaseOffset), 2)
        return (rawResponse * (1 - (2 *self.tolerance))) + self.tolerance

    def getDetuning(self, probability: float) -> float:

        # Adjust for known tolerance
        probability = min((max(probability - self.tolerance, 0)) / (1 - (2 * self.tolerance)), 1)
        return (2 * (np.arccos(np.sqrt(probability)) - (np.pi / 4))) / (2 * np.pi * self.tau)

    def plotDetuningResponse(
        self,
        ax: matplotlib.axes.Axes | None = None, 
        detuningRange: tuple[float, float] | None = None
    ) -> None:

        showPlot = False

        if ax is None:
            fig,ax = plt.subplots()
            showPlot = True
                
            fig.set_figwidth(8)
            fig.set_figheight(4)
            ax.set_xlabel("Detuning")
            ax.set_ylabel("Probability")
        
        offsets = np.linspace(-2, 2, 1000)
        if detuningRange is not None:
            offsets = np.linspace(detuningRange[0], detuningRange[1], 1000)

        tempData = [self.outcomeProb(offset) for offset in offsets]

        # fig, ax = plt.subplots(figsize = (8, 4))
        ax.plot(offsets, tempData)

        ax.axvline(0, 0, 1, alpha=0.5, linestyle="--")
        if showPlot:
            ax.axhline(self.tolerance, 0, 1, alpha = 0.3)
            ax.axhline(1 - self.tolerance, 0, 1, alpha = 0.3)
            plt.ylim(-0.1, 1.05)
            plt.title("Probability vs Offset")
            plt.xlim(-2, 2)
            plt.show()
            return
        
        ax.set_ylim(0, 1.1)

        return

