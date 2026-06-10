import numpy as np
import matplotlib.pyplot as plt

import scipy.stats

import matplotlib.axes

from .ramsey_pid import RamseyPID
from .ramsey_dummy_pulse import RamseyDummyPulse
from .feedback_method import FeedbackMethod

from typing import Literal

class RamseyFeedback(FeedbackMethod):

    def __init__(
        self, 
        ramseyPulse: RamseyDummyPulse,
        ramseyPID: RamseyPID,
        numShots: int = 1,
        seed: int = 42,
        variableResonance: Literal["Constant", "Variable", "Skip", "Rolling"] = "Constant",
    ) -> None:
        super().__init__(numShots, seed)

        self.ramseyPulse: RamseyDummyPulse = ramseyPulse
        self.ramseyPID: RamseyPID = ramseyPID
        self.variableResonance: str  = variableResonance

        self.shotHistory: list[int] = []
        if self.variableResonance == "Rolling" or self.variableResonance == "Variable":
            self.shotHistory = self.randomGenerator.binomial(1, 0.5, self.numShots).tolist()

        return

    # Get the number of resonance values to use per feedback iteration
    def getNumShots(self) -> int:
        if self.variableResonance == "Constant" or self.variableResonance == "Rolling":
            return 1
        return self.numShots
    
    def getShotProb(self, detuning: float, numFlipped: int) -> float:
        if numFlipped > self.numShots:
            raise ValueError("Num Flipped cannot excede the number of shots")
        return self.getShotProbs(detuning)[numFlipped]
    def getShotProbs(self, detuning: float) -> list[float]:
        return scipy.stats.binom.pmf(np.arange(0, self.numShots + 1), self.numShots, self.ramseyPulse.outcomeProb(detuning)).tolist()

    def getShotResult(
        self, 
        detuning: list[float],
        randomNum: float | None = None,
        iteration: int = 0, 
        guessFrequency: float = 0,
        averageFrequency: float = 0,
    ) -> tuple[int, float]:

        # Get the shot result for this single shot
        shotResult = self.getShot(detuning)

        # Get the detuning detected based on the shot result
        measuredDetuning = self.getShotDetuning(shotResult)

        # Get the delta for the guess based on this result and the given controller
        deltaGuess = self.ramseyPID.deltaGuess(measuredDetuning)

        return shotResult, deltaGuess

    def getShot(
        self, 
        detuning: list[float],
    ) -> int:

        if self.variableResonance == "Rolling":
            self.shotHistory.pop(0)
            self.shotHistory.append(self.randomGenerator.binomial(1, self.ramseyPulse.outcomeProb(detuning[0])))
            return np.sum(self.shotHistory)
        elif self.variableResonance == "Variable":
            for i in range(len(detuning)):
                self.shotHistory[i] = self.randomGenerator.binomial(1, self.ramseyPulse.outcomeProb(detuning[i]))
            return np.sum(self.shotHistory)
        return self.randomGenerator.binomial(self.numShots, self.ramseyPulse.outcomeProb(detuning[0]))

    def getShotDetuning(self, shotResult: int) -> float:

        # Measured probability of the flipped state
        shotProbability = shotResult / self.numShots
        return self.ramseyPulse.getDetuning(shotProbability)

    def plotDetuningResponse(
        self,
        ax: matplotlib.axes.Axes | None = None, 
        detuningRange: tuple[float, float] | None = None
    ) -> None:

        self.ramseyPulse.plotDetuningResponse(ax, detuningRange)
        return

    def plotDetuningHeatmap(
        self,
        detuningRange: tuple[float, float] | None = None
    ) -> None:

        offsets = np.linspace(-2, 2, 1000)
        if detuningRange is not None:
            offsets = np.linspace(detuningRange[0], detuningRange[1], 1000)

        shotNums = np.arange(self.numShots + 1)

        # Matrix of each PSD for each swept parameter
        outcomeProbData = []

        # Make a matrix of the PSD's
        for det in offsets:
            outcomeProbData.append(self.getShotProbs(det))

        outcomeProbData = np.array(outcomeProbData).transpose().tolist()

        # Figure and axis to plot onto
        fig, ax = plt.subplots()
        fig.set_figheight(5)
        fig.set_figwidth(6)

        X,Y = np.meshgrid(offsets, shotNums)
        pcolor = ax.pcolormesh(X, Y, outcomeProbData, shading='nearest')
        # ax.set_xscale('log')
        # ax.set_xbound(lower=frequencies[1], upper=frequencies[-1])
        ax.set_xlabel("Detuning")
        ax.set_ylabel("Measured Flips")
        plt.colorbar(pcolor, label="Probability")
        plt.show()
        return
    
