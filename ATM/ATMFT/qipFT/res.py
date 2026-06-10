import numpy as np
import numpy.typing as npt

import scipy.signal

import matplotlib.pyplot as plt
import matplotlib.axes
from matplotlib.typing import ColorType

from typing import Literal

from .sim_time import SimTimes

from .clr_noise import ColoredNoise


class Resonance:

    def __init__(
        self, 
        times: SimTimes,
        pinkNoisePower: float, 
        whiteNoisePower: float, 
        seed: int, 
        toneFreqs: list[float] = [], 
        toneAmps: float | list[float] = 0
    ) -> None:

        # Times that the resonance is defined at
        self.times: SimTimes = times

        # True resonance values at each iteration and the noisy resonance values
        # self.trueResonance: npt.NDArray[np.floating]
        self.noisyResonance: npt.NDArray[np.floating]

        # Noise value at each iteration
        self.pinkNoisePower: float = pinkNoisePower
        self.whiteNoisePower: float = whiteNoisePower
        self.seed: int = seed
        self.noiseValues: npt.NDArray[np.floating]

        # Tone frequencies and amplitudes
        self.toneFrequencies: list[float] = toneFreqs
        self.toneAmps: list[float] = toneAmps if isinstance(toneAmps, list) else [toneAmps]

        self.setResonance()
        return

    def getSeed(self) -> int:
        return self.seed

    def getTimes(self) -> npt.NDArray[np.floating]:
        return self.times.getTimes()

    def getResonance(self, index: int) -> float:
        return self.noisyResonance[index]
    def getResonances(self, dataRange: tuple[int, int] | None = None) -> npt.NDArray[np.floating]:
        if dataRange is None:
            return self.noisyResonance
        return self.noisyResonance[dataRange[0]:dataRange[1]]
    def setResonance(self) -> None:

        self.resonance = np.array([self.toneResonance(t) for t in self.times.times])
        self.setNoiseValues(self.pinkNoisePower, self.whiteNoisePower, self.seed)
        self.noisyResonance = self.resonance + self.noiseValues
        self.noiseValues = np.array([])
        return

    def getNumIterations(self) -> int:
        return self.times.getNumTimes()
    def getdt(self) -> float:
        return self.times.getdt()

    def toneResonance(self, t: float) -> float:
        res = 0
        for i, f in enumerate(self.toneFrequencies):
            res += (np.sin(t * (2 * np.pi * f)) * 
                    (self.toneAmps[i if i < len(self.toneAmps) else -1] / 
                    len(self.toneFrequencies)))
        return res

    def getToneFrequencies(self) -> list[float]:
        return self.toneFrequencies

    def setNoiseValues(self, pinkNoisePower: float, whiteNoisePower: float, seed: int) -> None:

        coloredNoise = ColoredNoise(seed)

        # Set the noise power
        self.pinkNoisePower = pinkNoisePower
        self.whiteNoisePower = whiteNoisePower

        # Noise amount to return
        self.noiseValues = np.zeros(self.times.totalIterations)

        # Loop over the types of noise to add
        self.noiseValues += coloredNoise.pinkNoise(self.pinkNoisePower, 
                                                   self.times.totalIterations, 
                                                   self.times.dt)

        self.noiseValues += coloredNoise.whiteNoise(whiteNoisePower, 
                                                    self.times.totalIterations)
        return

    def plotPSD(
        self, 
        ax: matplotlib.axes.Axes | None = None, 
        title: str = "", 
        label: str = "",
        alpha: float | None = None,
        color: ColorType | None = None,
        linewidth: float | None = None,
        dotsize: float | None = None,
        zorder: int | None = None,
        showDots: bool = True,
        scaling: Literal["loglog", "logx", "logy", "normal"] = "loglog",
    ) -> None:


        (psdFreqs, psdVals) = scipy.signal.welch(self.noisyResonance, 
                                                 1/self.times.getdt(), 
                                                 nperseg=2**14, 
                                                 scaling="density")

        diffs = [abs(psdFreqs[0] - toneFreq) for toneFreq in self.toneFrequencies]

        closestIndicies = [0*i for i in range(len(self.toneFrequencies))]

        for i, f in enumerate(psdFreqs):
            for j, diff in enumerate(diffs):
                testDiff = abs(f - self.toneFrequencies[j])
                if testDiff < diff:
                    diffs[j] = testDiff
                    closestIndicies[j] = i

        makePlot = (ax is None)

        if makePlot:
            _, ax = plt.subplots(figsize=(8, 6))
        ax.set_xlabel("Frequency" if makePlot else "")
        ax.set_ylabel("PSD" if makePlot else "")
        ax.set_title("Larmor PSD" if makePlot else title)

        if scaling != "normal":
            if scaling != "logy":
                ax.set_xscale("log")
            if scaling != "logx":
                ax.set_yscale("log")

        alph = alpha if alpha is not None else 1

        ax.plot(psdFreqs[:-2],
                psdVals[:-2],
                label=label,
                alpha = alph,
                color=color,
                zorder=zorder,
                linewidth=linewidth if linewidth is not None else 1)

        if showDots:
            ax.scatter([psdFreqs[i] for i in closestIndicies],
                       [psdVals[i] for i in closestIndicies], 
                       color=color,
                       zorder=zorder,
                       linewidths=dotsize if dotsize is not None else 1)

        if makePlot:
            plt.show()
        return 

