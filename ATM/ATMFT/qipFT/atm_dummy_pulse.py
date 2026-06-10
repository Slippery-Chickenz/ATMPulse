import numpy as np
import matplotlib.pyplot as plt

import matplotlib.axes

class ATMDummyPulse:

    def __init__(
        self, 
        tolerance: float, 
        sensitivity: float, 
        pulseRange: float, 
        falloff: float,
    ):

        # Set the attributes
        self.sensitivity = sensitivity
        self.range = pulseRange
        self.falloff = falloff
        self.tolerance = tolerance
        return
    
    def outcomeProb(self, detuning: float) -> float:

        if detuning < -(self.range / 2) - self.falloff:
            return self.tolerance

        elif detuning < -self.range / 2:
            return self.tolerance

        elif detuning < -self.sensitivity / 2:
            return self.tolerance

        elif detuning < self.sensitivity / 2:
            return ((((1 - self.tolerance) - self.tolerance) * 
                    ((detuning + (self.sensitivity / 2)) / 
                    self.sensitivity)) + self.tolerance)

        elif detuning < self.range / 2:
            return 1 - self.tolerance
            
        elif detuning < self.falloff + self.range / 2:
            return ((1 - 2 * self.tolerance) * 
                    (1 - (detuning - (self.range / 2)) / 
                    self.falloff) + self.tolerance)

        return self.tolerance
    
    def getRange(self) -> float:
        return self.range 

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
        
        offsets = np.linspace(-self.range / 2 - 2 * self.falloff, 
                              self.range / 2 + 2 * self.falloff, 
                              1000)
        if detuningRange is not None:
            offsets = np.linspace(detuningRange[0], detuningRange[1], 1000)

        tempData = [self.outcomeProb(offset) for offset in offsets]
        tempData2 = [self.outcomeProb(-offset) for offset in offsets]

        # fig, ax = plt.subplots(figsize = (8, 4))
        ax.plot(offsets, tempData, label = "Pos")
        ax.plot(offsets, tempData2, label = "Neg")

        ax.axvline(0, 0, 1, alpha=0.5, linestyle="--")
        if showPlot:
            ax.axhline(self.tolerance, 0, 1, alpha = 0.3)
            ax.axhline(1 - self.tolerance, 0, 1, alpha = 0.3)
            plt.vlines([-self.sensitivity / 2, 
                        self.sensitivity / 2, 
                        -self.range / 2, 
                        self.range / 2, 
                        self.range / 2 + self.falloff, 
                        -self.range / 2 - self.falloff],
                       -1, 2, 
                       alpha = 0.3)
            plt.legend()
            plt.ylim(-0.1, 1.05)
            plt.title("Probability vs Offset")
            plt.show()
            return
        
        ax.set_ylim(0, 1.1)

        return
    
