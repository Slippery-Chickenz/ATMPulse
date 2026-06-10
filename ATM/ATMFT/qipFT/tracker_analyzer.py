import numpy as np

from typing import Literal
from matplotlib.typing import ColorType

import matplotlib.pyplot as plt
import matplotlib.axes

import scipy.signal
# from astropy.timeseries import LombScargle

from multiprocessing.pool import Pool
from functools import partial

from .sim_time import SimTimes
from .tracker_result import TrackerResult
from .tracker_params import TrackerParams, TrackerParam, ParamDict
from .freq_tracker import FrequencyTracker
from .atm_dummy_pulse import ATMDummyPulse
from .atm_feedback import ATMFeedback
from .bin_pid import BinaryPID
from .ramsey_feedback import RamseyFeedback
from .ramsey_dummy_pulse import RamseyDummyPulse
from .ramsey_pid import RamseyPID
from .res import Resonance
from .feedback_method import FeedbackMethod

def createTracker(params: TrackerParams, startingGuess: float) -> FrequencyTracker:
    """
    Create a frequency tracker object with a given list of parameters
    """

    feedbackMethod: FeedbackMethod

    if params.getFeedbackMethod() == "ATM":
        pulse = ATMDummyPulse(params.getParam("Tolerance"), 
                              params.getParam("Sensitivity"), 
                              params.getParam("Range"),
                              params.getParam("Falloff"))

        bPID = BinaryPID(params.getParam("k_p"), 
                         int(params.getParam("GainHistorySize")),
                         params.getParam("DynamicGainRatio"),
                         params.getParam("k_i"), 
                         params.getParam("k_d"))
        feedbackMethod = ATMFeedback(pulse, bPID, int(params.getParam("Seed")))
    else:
        pulse = RamseyDummyPulse(params.getParam("PulseAmplitude"),
                                 params.getParam("PulseTau"),
                                 params.getParam("Tolerance"))
        ramseyPID = RamseyPID(params.getParam("k_p"), 
                              params.getParam("k_i"), 
                              params.getParam("k_d"))
        feedbackMethod = RamseyFeedback(pulse, 
                                        ramseyPID, 
                                        numShots=int(params.getParam("NumShots")), 
                                        seed=int(params.getParam("Seed")),
                                        variableResonance=params.getVariableResonance())

    resonance = Resonance(SimTimes(int(params.getParam("NumIterations")), params.getParam("dt")),
                          params.getParam("PinkNoiseLevel"), 
                          params.getParam("WhiteNoiseLevel"), 
                          int(params.getParam("Seed")), 
                          params.getToneFreqs(), 
                          params.getToneAmps())

    # Construct the Frequency tracker and set all the parameters
    tracker = FrequencyTracker(feedbackMethod,
                               resonance,
                               startingGuess)
    return tracker

class TrackerAnalyzer:

    def __init__(self, params: ParamDict) -> None:

        # Params to analyze
        self.params: TrackerParams = TrackerParams(params)

        # Tracker Results to analyze
        self.trackerResults: list[TrackerResult] = []

        # Starting guesses to simulate
        gain = self.params.getParam("k_p")
        sens = self.params.getParam("Sensitivity")
        self.startingGuesses: list[float] = np.arange(0, gain, sens/12).tolist()

        # PSD and frequencies for the raw data using welch
        self.psdFreqs: list[float] = []
        self.psdVals: list[list[float]] = []
        self.averagedPSD: list[float] = []

        # Frequencies and values that define the probeable area of the PSD
        self.probeAreaFreqs: list[float] = []
        self.probeCeil: list[float] = []
        self.probeFloor: list[float] = []
        return

    def setStartingGuesses(self, guesses: float | list[float]) -> None:
        self.startingGuesses = guesses if isinstance(guesses, list) else [guesses]
        return

    def getResult(self, index: int) -> TrackerResult:
        return self.trackerResults[index]

    def getMinPSDValue(self, index: int | None = None) -> float:
        values = self.getPSD()[1] if index is None else self.psdVals[index]
        return min(values)
    def getMaxPSDValue(self, index: int | None = None) -> float:
        values = self.getPSD()[1] if index is None else self.psdVals[index]
        return max(values[:-2])

    def getResonance(self, index: int = 0) -> Resonance:
        return self.trackerResults[index].getResonance()

    def getStartingGuesses(self) -> list[float]:
        return self.startingGuesses

    def analyzeTracker(self, multiThread: bool = True, showProgressBar = False) -> None:

        if not multiThread:
            for startingGuess in self.startingGuesses:
                self.trackerResults.append(createTracker(self.params, startingGuess).runSimulation(showProgressBar))
            return


        # Pool for calculating response
        poolSize: int = 6
        responsePool: Pool = Pool(poolSize)

        testFunction = partial(TrackerAnalyzer.testStartingGuess, self.params)
        self.trackerResults = responsePool.map(testFunction, tuple(self.startingGuesses))
        return

    @staticmethod
    def testStartingGuess(params: TrackerParams, startingGuess: float) -> TrackerResult:
        return createTracker(params, startingGuess).runSimulation()

    def getParam(self, paramName: TrackerParam) -> float:
        return self.params.getParam(paramName)
    def getParams(self) -> TrackerParams:
        return self.params

    def constructFigure(
        self,
        ax: matplotlib.axes.Axes | None, 
        figureSize: tuple[float, float],
        xLabel: str,
        yLabel: str,
        axTitle: str,
        scaling: Literal["loglog", "logx", "logy", "normal"] = "normal"
    ) -> matplotlib.axes.Axes:

        if ax is None:
            _, ax = plt.subplots(figsize=figureSize)
            ax.set_xlabel(xLabel)
            ax.set_ylabel(yLabel)
            ax.set_title(axTitle)

        if scaling != "normal":
            if scaling != "logy":
                ax.set_xscale("log")
            if scaling != "logx":
                ax.set_yscale("log")
        return ax

    def plotIterations(
        self, 
        ax: matplotlib.axes.Axes | None = None, 
        title: str = "", 
        color: ColorType | None = None,
        dataToPlot: list[str] = ["RawGuess", "NoisyResonance"],
        plotRange: tuple[int, int] = (0, -1),
        label: list[str] | str | None = None,
        alpha: float | None = None,
        trackerIndex: int | list[int] = 0,
        transpose: bool = False,
        showSensRegion: bool = False,
    ) -> None:


        if showSensRegion and "NoisyResonance" in dataToPlot:
            dataToPlot.remove("NoisyResonance")

        showPlot = ax is None
        ax = self.constructFigure(ax, 
                                  (20 / 2 if not transpose else 5, 5 / 2 if not transpose else 6), 
                                  "Time (s)" if not transpose else "Guess Frequency (MHz)", 
                                  "Guess Frequency (MHz)" if not transpose else "Time (s)", 
                                  title)

        alph: float = 0.5 if len(dataToPlot) > 1 else 1
        if alpha is not None:
            alph = alpha

        trackersToPlot = ([self.trackerResults[trackerIndex]]
                          if isinstance(trackerIndex, int) 
                          else [self.trackerResults[i] for i in trackerIndex])

        for i, trackerToPlot in enumerate(trackersToPlot):
            for data in dataToPlot:
                xData, yData = trackerToPlot.getData(data, plotRange)
                if transpose:
                    xData, yData = yData, xData
                ax.scatter(xData,
                           yData,
                           alpha=alph / 2,
                           color=color)
                ax.plot(xData,
                        yData,
                        label=data if label is None else label[i % len(label)] if isinstance(label, list) else label,
                        alpha=alph,
                        color=color)

        if showSensRegion:
            plotTimes, noisyRes = trackersToPlot[0].getData("NoisyResonance")
            upperSens = noisyRes + (self.getParam("Sensitivity") / 2)
            lowerSens = noisyRes - (self.getParam("Sensitivity") / 2)

            upperSens = upperSens[plotRange[0]:plotRange[1]]
            lowerSens = lowerSens[plotRange[0]:plotRange[1]]

            # Find the values of where to shade the plot
            whereToFill = [
                upperSens[i] > lowerSens[i] 
                for i in range(len(plotTimes))
            ]

            xData = plotTimes if not transpose else lowerSens
            yData = lowerSens if not transpose else plotTimes

            # Plot Floor lines
            tempLines = ax.plot(xData, 
                                yData,
                                # label="Sens Region",
                                alpha = alph,
                                color = color)
            # Get the color of the floor line to make the ceil and shaded area the same color
            color = tempLines[0].get_color()

            xData = plotTimes if not transpose else upperSens
            yData = upperSens if not transpose else plotTimes

            # Plot ceiling lines
            ax.plot(xData, 
                    yData, 
                    alpha = alph, 
                    color = color)

            if not transpose:
                # Fill inbetween
                ax.fill_between(plotTimes, 
                                lowerSens, 
                                upperSens, 
                                where=whereToFill, 
                                alpha = 0.3, 
                                interpolate = True, 
                                color=color)
            else:
                ax.fill_betweenx(plotTimes, 
                                 lowerSens, 
                                 upperSens, 
                                 where=whereToFill, 
                                 alpha = 0.3, 
                                 interpolate = True, 
                                 color=color)

        ax.legend(loc = "upper left", fontsize='small')
        if showPlot:
            plt.show()

        return

    def getMaxDetuning(self, index: int | list[int] | None = None) -> float:
        if index is None:
            index = [i - 1 for i in range(len(self.trackerResults))]
        indices: list[int] = index if isinstance(index, list) else [index]
        maxDetunings = [self.trackerResults[i].getMaxDetuning() for i in indices]
        return max(maxDetunings)
    def getMinDetuning(self, index: int | list[int] | None = None) -> float:
        if index is None:
            index = [i - 1 for i in range(len(self.trackerResults))]
        indices: list[int] = index if isinstance(index, list) else [index]
        minDetunings = [self.trackerResults[i].getMinDetuning() for i in indices]
        return max(minDetunings)

    def plotOnResponse(
        self, 
        ax: matplotlib.axes.Axes | None = None, 
        title: str = "", 
        color: ColorType | None = None,
        plotRange: tuple[float, float] = (0, -1),
        label: str | None = None,
        alpha: float | None = None,
        plotResponse: bool = True,
        trackerIndices: int | list[int] = 0,
    ) -> None:
        return
        showPlot = ax is None

        ax = self.constructFigure(ax, (5, 7), "Guess Frequency", "Time (s)", title)

        alph: float = 1 if alpha is None else alpha
        trackersToPlot: list[int] = (trackerIndices 
                                     if isinstance(trackerIndices, list) 
                                     else [trackerIndices])

        for index in trackersToPlot:

            noisyRes = self.trackerResults[index].getData("NoisyResonance")
            rawGuess = self.trackerResults[index].getData("RawGuess")

            plotData = (noisyRes + rawGuess)[plotRange[0]:plotRange[1]]
            
            ax.plot(plotData,
                    self.trackerResults[0].getTimes().getTimes()[plotRange[0]:plotRange[1]],
                    label="" if label is None else label,
                    alpha=alph,
                    color=color)

        if plotResponse:
            self.plotResponse(ax, 
                              detuningRange=(1.2 * ax.get_xlim()[0], 
                                             1.2 * ax.get_xlim()[1]))

        ax.legend(loc = "upper left", fontsize='small')
        if showPlot:
            plt.show()
        return

    def plotResponse(
        self,
        ax: matplotlib.axes.Axes,
        detuningRange: tuple[float, float] | None = None
    ) -> None:

        # Make a dummy ATM Pulse
        dummyPulse = ATMDummyPulse(self.getParam("Tolerance"),
                                   self.getParam("Sensitivity"),
                                   self.getParam("Range"),
                                   self.getParam('Falloff'))
        responseAxis = ax.twinx()
        dummyPulse.plotDetuningResponse(responseAxis, detuningRange)
        return

    def getClosestFrequencies(
        self, 
        freqs: list[float], 
        tones: list[float] = []
    ) -> list[int]:

        if len(tones) == 0:
            tones = self.trackerResults[0].getResonance().getToneFrequencies()

        diffs = [abs(freqs[0] - toneFreq) for toneFreq in tones]

        closestIndicies = [0*i for i in range(len(tones))]

        for i, f in enumerate(freqs):
            for j, diff in enumerate(diffs):
                testDiff = abs(f - tones[j])
                if testDiff < diff and testDiff < 10:
                    diffs[j] = testDiff
                    closestIndicies[j] = i
        
        return closestIndicies

    def getToneFrequencies(self) -> list[float]:
        return [self.psdFreqs[i] for i in self.getClosestFrequencies(self.psdFreqs)]

    def getPSDValues(self, freqs: list[float], index: int | None = None) -> list[float]:
        if index is None:
            return [self.averagedPSD[i] 
                    for i 
                    in self.getClosestFrequencies(self.psdFreqs, freqs)]

        return [self.psdVals[index][i] 
                for i 
                in self.getClosestFrequencies(self.psdFreqs, freqs)]

    def getPSD(self, index: int | None = None) -> tuple[list[float], list[float]]:
        if len(self.psdFreqs) == 0:
            self.calcPSD()
        if index is None:
            return self.psdFreqs, self.averagedPSD
        return self.psdFreqs, self.psdVals[index]

    def calcPSD(self) -> None:

        for result in self.trackerResults:
            (f, S) = scipy.signal.welch(result.getData("RawGuess")[1], 
                                        1/self.trackerResults[0].getdt(), 
                                        window="hann",
                                        # nperseg=2**14, 
                                        # nperseg=2048, 
                                        # nperseg=1024, 
                                        nperseg=2**12, 
                                        scaling="density",
                                        return_onesided=True)
            tempFreq = f.tolist()
            tempVals = S.tolist()
            if not (isinstance(tempFreq, list) and isinstance(tempVals, list)):
                raise ArithmeticError("Error calculating PSD")
            self.psdFreqs = tempFreq
            self.psdVals.append(tempVals)

        self.averagedPSD = np.average(self.psdVals, axis=0).tolist()
        # self.psdVals = []
        return

    def plotTonePSDPeaks(
        self, 
        ax: matplotlib.axes.Axes | None = None, 
        title: str | None = None, 
        label: str = "",
        alpha: float | None = None,
        color: ColorType | None = None,
        scaling: Literal["loglog", "logx", "logy", "normal"] = "loglog",
        index: int | None = None,
        zorder: int | None = None,
        linewidth: float | None = None,
    ) -> None:

        makePlot = (ax is None)

        ax = self.constructFigure(ax, 
                                  (8, 6), 
                                  "Frequency", 
                                  "PSD", 
                                  title if title is not None else "", 
                                  scaling)

        alph = alpha if alpha is not None else 1

        if len(self.psdFreqs) == 0:
            self.calcPSD()

        closestIndicies = self.getClosestFrequencies(self.psdFreqs)

        plotFreqs = [self.psdFreqs[i] for i in closestIndicies]

        tempPSDValues = self.averagedPSD if index is None else self.psdVals[index]
        plotPSDValues = [tempPSDValues[i] for i in closestIndicies]

        ax.scatter(plotFreqs, 
                   plotPSDValues, 
                   label=label if label is not None else "{:.3e}".format(plotPSDValues[0]), 
                   alpha = alph, 
                   color=color,
                   zorder=zorder,
                   linewidths=linewidth if linewidth is not None else 1,
                   marker="o")
        # if len(plotFreqs) == 1:
        # else:
        #     ax.plot(plotFreqs, plotPSDValues, label=label, alpha = alph, color = color)

        if makePlot:
            plt.show()
        return 

    def plotProbeArea(
        self,
        ax: matplotlib.axes.Axes | None = None,
        title: str = "",
        label: str = "",
        alpha: float | None = None,
        color: ColorType | None = None,
        scaling: Literal["loglog", "logx", "logy", "normal"] = "loglog"
    ) -> None:

        makePlot = (ax is None)
        ax = self.constructFigure(ax, (8, 6), "Frequency", "PSD", title, scaling)

        alph = alpha if alpha is not None else 0.5

        # Find the values of where to shade the plot
        shadeXVals = self.probeAreaFreqs
        shadeFloorVals = self.probeFloor
        shadeCeilVals = self.probeCeil
        whereToFill = [
            shadeCeilVals[i] > shadeFloorVals[i] 
            for i in range(len(shadeCeilVals))
        ]

        # Plot Floor lines
        tempLines = ax.plot(self.probeAreaFreqs, 
                            self.probeFloor,
                            label=label,
                            alpha = alph,
                            color = color)
        # Get the color of the floor line to make the ceil and shaded area the same color
        color = tempLines[0].get_color()

        # Plot ceiling lines
        ax.plot(self.probeAreaFreqs, 
                self.probeCeil, 
                alpha = alph, 
                color = color)

        # Fill inbetween
        ax.fill_between(shadeXVals, 
                        shadeFloorVals, 
                        shadeCeilVals, 
                        where=whereToFill, 
                        alpha = 0.3, 
                        interpolate = True, 
                        color=color)

        if label != "":
            ax.legend()
        if makePlot:
            plt.show()
        return
    
    def plotPSD(
        self,
        ax: matplotlib.axes.Axes | None = None,
        figsize: tuple[float, float] = (4, 3),
        title: str = "",
        label: str = "",
        alpha: float | None = None,
        color: ColorType | None = None,
        # lombscar: bool = False,
        scaling: Literal["loglog", "logx", "logy", "normal"] = "loglog",
        # showProbeArea: bool = False,
        index: int | list[int] | None = None,
        linewidth: float | None = None,
        zorder: int | None = None,
        plotResonancePSD: bool = False,
    ) -> None:

        makePlot = (ax is None)
        ax = self.constructFigure(ax, figsize, "Frequency", "PSD", title, scaling)

        alph: float = alpha if alpha is not None else 1

        #if lombscar:
            # f, S = LombScargle(self.times, 
                                #self.rawGuesses).autopower(normalization="psd")
        if len(self.psdFreqs) == 0:
            self.calcPSD()

        if index is None:
            ax.plot(self.psdFreqs[:-2],
                    self.averagedPSD[:-2],
                    label=label,
                    alpha = alph,
                    linewidth = linewidth if linewidth is not None else 1,
                    color=color,
                    zorder=zorder)
        else:
            index = [index] if isinstance(index, int) else index
            for i in index:
                ax.plot(self.psdFreqs[:-2],
                        self.psdVals[i][:-2],
                        label=label,
                        alpha = alph,
                        linewidth = linewidth if linewidth is not None else 1,
                        color=color,
                        zorder=zorder)

        if plotResonancePSD:
            self.getResonance().plotPSD(ax, 
                                        color="black", 
                                        alpha=0.2,
                                        label="" if label != "" else "",
                                        scaling=scaling)

        ax.set_ylim(self.getMinPSDValue() / 10, self.getMaxPSDValue() * 10)
        if makePlot:
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("PSD")
            if label != "":
                ax.legend()
            plt.show()
        return 




