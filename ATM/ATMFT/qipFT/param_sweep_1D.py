import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as cm
import matplotlib.axes

from tqdm import tqdm

from multiprocessing.pool import Pool
from functools import partial

from .tracker_params import TrackerParam, ParamDict
from .tracker_analyzer import TrackerAnalyzer

from typing import Mapping

class ParameterSweep1D:
    """
    Holds all data about sweeping frequency tracking parameters in one dimension.
    """

    def __init__(
        self, 
        sweepParamVals: Mapping[TrackerParam, list[float] | list[list[float]]],
        params: ParamDict = {}
    ) -> None:
        """
        Initializes 1D sweep instance based on 
        """

        # Params to be kept constant over the sweep
        self.params: ParamDict = dict(params)

        # Parameters being swept over
        self.sweepParamVals: dict[TrackerParam, list[float] | list[list[float]]]
        self.sweepParamVals = dict(sweepParamVals)

        # Length of the sweep
        self.sweepSize = len(next(iter(sweepParamVals.values())))

        # Make sure all the lists in the sweep parameters are the same size
        for sweepParam in sweepParamVals:
            if len(sweepParamVals[sweepParam]) != self.sweepSize:
                raise ValueError("All swept parameters should sweep "
                                 "over the same number of values.")

        # Hold all the frequency tracker results when sweeping
        self.results: list[TrackerAnalyzer] = []

        return

    def getMinPSDValue(self) -> float:
        return min(r.getMinPSDValue() for r in self.results)
    def getMaxPSDValue(self) -> float:
        return max(r.getMaxPSDValue() for r in self.results)

    def perform1DSweep(
        self, 
        progressBar = True, 
        startingPoints: list[list[float]] | list[float] | float | None = None,
        multiThread = False,
    ) -> None:

        if not multiThread:
            # Loop over the size of the sweep param
            for i in tqdm(range(self.sweepSize), disable=not progressBar, leave=False):
                # Set the sweep parameters for this run
                for sweepParm in self.sweepParamVals:
                    self.params[sweepParm] = self.sweepParamVals[sweepParm][i]

                self.results.append(TrackerAnalyzer(self.params))
                if startingPoints is not None:
                    if isinstance(startingPoints, list):
                        self.results[-1].setStartingGuesses(startingPoints[i] 
                                                            if i < len(startingPoints)
                                                            else startingPoints[-1])
                    else:
                        self.results[-1].setStartingGuesses(startingPoints)

                self.results[-1].analyzeTracker()
            return

        startingGuesses = []
        sweepVals = []
        for i in range(self.sweepSize):
            if startingPoints is not None:
                if isinstance(startingPoints, list):
                    tempList = startingPoints[i] if i < len(startingPoints) else startingPoints[-1]
                    if isinstance(tempList, list):
                        startingGuesses.append(tempList[i] if i < len(tempList) else tempList[-1])
                    else:
                        startingGuesses.append([tempList])
                else:
                    startingGuesses.append([startingPoints])
            else:
                startingGuesses.append([])
            for sweepParam in self.sweepParamVals:
                sweepVals.append({sweepParam: self.sweepParamVals[sweepParam][i]})

        # Pool for calculating response
        poolSize: int = 6
        responsePool: Pool = Pool(poolSize)

        testFunction = partial(ParameterSweep1D.analyzeOneTracker, self.params)
        self.results = responsePool.starmap(testFunction, zip(sweepVals, startingGuesses))
        return

    @staticmethod
    def analyzeOneTracker(
        params: ParamDict, 
        sweepParamVals: dict[TrackerParam, float | list[float]], 
        startingGuesses: list[float]
    ) -> TrackerAnalyzer:

        # Set the sweep parameters for this run
        for sweepParam in sweepParamVals:
            params[sweepParam] = sweepParamVals[sweepParam]

        analyzer = TrackerAnalyzer(params)
        if len(startingGuesses) > 0:
            analyzer.setStartingGuesses(startingGuesses)
        analyzer.analyzeTracker(multiThread=False)
        return analyzer

    def getResult(self, index: int) -> TrackerAnalyzer:
        return self.results[index]
    def getResults(self) -> list[TrackerAnalyzer]:
        return self.results

    def plotIterations(
        self,
        sweepParam: TrackerParam,
        figSize: tuple[float, float] = (12, 6),
        plotRange: tuple[int, int] = (0, 20),
        transpose: bool = False,
        showSensRegion: bool = False,
    ) -> None:

        # Figure and axis to plot onto
        fig, ax = plt.subplots(nrows=1, ncols=1, 
                                 sharey=True, sharex=True, 
                                 layout="tight")

        fig.suptitle(sweepParam) #, y=0.9)

        # If it is a single plot then reset the size and 
        # plot all the data onto the single plot
        fig.set_figwidth(figSize[0])
        fig.set_figheight(figSize[1])

        # Set the color map for the lines
        colorMapString = "rainbow"
        colorMap = plt.get_cmap(colorMapString)
        colorBarNorm = cm.Normalize(vmin=self.results[0].getParam(sweepParam),
                                    vmax=self.results[-1].getParam(sweepParam))
        scalarMap = plt.cm.ScalarMappable(cmap=colorMap, 
                                   norm=colorBarNorm)

        self.results[0].plotIterations(ax, 
                                       dataToPlot=["NoisyResonance"], 
                                       label="Noisy Resonance", 
                                       title="",
                                       # color="white",
                                       alpha=1,
                                       plotRange=plotRange,
                                       transpose=transpose,
                                       showSensRegion=showSensRegion)

        # Plot the iterations for each tracker result
        for i in range(len(self.results) - 1, -1, -1):
            psdLabel = "{}".format(round(self.results[i].getParam(sweepParam), 4))
            c = scalarMap.to_rgba(np.array([self.results[i].getParam(sweepParam)]))[0]
            self.results[i].plotIterations(ax, 
                                           dataToPlot=["RawGuess"], 
                                           label=psdLabel, 
                                           title="",
                                           color=c,
                                           alpha=0.5,
                                           plotRange=plotRange,
                                           transpose=transpose)
                                           
            ax.set_xlabel("Time ($\\mu$s)")
            ax.set_ylabel("Frequency (MHz)")

        ax.legend()
        plt.show()
        return

    def plotIterationsOnResponse(
        self,
        sweepParam: TrackerParam,
        figSize: tuple[float, float] = (5, 7),
        plotRange: tuple[float, float] = (0, -1)
    ) -> None:

        # Figure and axis to plot onto
        fig, ax = plt.subplots(nrows=1, ncols=1, 
                               sharey=True, sharex=True, 
                               layout="tight")

        fig.suptitle(sweepParam)

        # If it is a single plot then reset the size and 
        # plot all the data onto the single plot
        fig.set_figwidth(figSize[0])
        fig.set_figheight(figSize[1])

        # Set the color map for the lines
        colorMapString = "rainbow"
        colorMap = plt.get_cmap(colorMapString)
        colorBarNorm = cm.Normalize(vmin=self.results[0].getParam(sweepParam),
                                    vmax=self.results[-1].getParam(sweepParam))
        scalarMap = plt.cm.ScalarMappable(cmap=colorMap, 
                                   norm=colorBarNorm)

        minDetuning = self.results[0].getMinDetuning()
        maxDetuning = self.results[0].getMaxDetuning()
        for res in self.results:
            minDet = res.getMinDetuning()
            maxDet = res.getMaxDetuning()
            if minDetuning > minDet:
                minDetuning = minDet
            if maxDetuning < maxDet:
                maxDetuning = maxDet

        self.results[0].plotResponse(ax, 
                                     detuningRange=(1.2 * minDetuning, 
                                                    1.2 * maxDetuning))

        # Plot the PSD for each tracker result
        for i in range(len(self.results) - 1, -1, -1):
            psdLabel = "{}".format(round(self.results[i].getParam(sweepParam), 4))
            c = scalarMap.to_rgba(np.array([self.results[i].getParam(sweepParam)]))[0]
            self.results[i].plotOnResponse(ax, 
                                           label=psdLabel, 
                                           title="",
                                           color=c,
                                           alpha=0.5,
                                           plotRange=plotRange,
                                           plotResponse=False)
            ax.set_xlabel("Frequency (MHz)")
            ax.set_ylabel("Time ($\\mu$s)")

        ax.legend()
        plt.show()

        return

    def plot1DPSD(
        self,
        sweepParam: TrackerParam,
        gridSize: tuple[int, int] = (1, 1), 
        showProbeArea: bool = False,
        figSize: tuple[float, float] | None = None, #(12, 6),
        plotTonePeaks: bool = False,
        plotResonancePSD: bool = False,
        logColorBar: bool = False,
    ) -> None:

        # Number of rows and columns in this plot
        nrows = gridSize[1]
        ncols = gridSize[0]

        # Figure and axis to plot onto
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, 
                                 sharey=True, sharex=True, 
                                 layout="tight")

        fig.suptitle(sweepParam) #, y=0.9)

        # If it is a single plot then reset the size and 
        # plot all the data onto the single plot
        if nrows == 1 and ncols == 1:
            fig.set_figwidth(figSize[0] if figSize is not None else 12)
            fig.set_figheight(figSize[1] if figSize is not None else 6)
            self.singlePlot(axes, 
                            sweepParam, 
                            showProbeArea, 
                            plotTonePeaks, 
                            plotResonancePSD,
                            logColorBar)
            return

        # If there is only one row then put the axes in a sublist 
        if nrows == 1 or ncols == 1:
            axes = [axes]

        fig.set_figwidth(figSize[0] if figSize is not None else 6.75)
        fig.set_figheight(figSize[1] if figSize is not None else 2 * nrows)

        self.tablePlot(axes, 
                       nrows, 
                       ncols, 
                       sweepParam, 
                       showProbeArea, 
                       plotTonePeaks,
                       plotResonancePSD)
        return

    def singlePlot(
        self, 
        ax: matplotlib.axes.Axes, 
        sweepParam: TrackerParam, 
        showProbeArea: bool = False,
        plotTonePeaks: bool = False,
        plotResonancePSD: bool = False,
        logColorBar: bool = False,
    ) -> None:


        # Set the color map for the lines
        colorMapString = "rainbow"
        colorMap = plt.get_cmap(colorMapString)
        if not logColorBar:
            colorBarNorm = cm.Normalize(vmin=self.results[0].getParam(sweepParam),
                                        vmax=self.results[-1].getParam(sweepParam))
        else:
            colorBarNorm = cm.LogNorm(vmin=self.results[0].getParam(sweepParam),
                                        vmax=self.results[-1].getParam(sweepParam))
        scalarMap = plt.cm.ScalarMappable(cmap=colorMap, 
                                          norm=colorBarNorm)

        # Plot the PSD for each tracker result
        for i in range(len(self.results) - 1, -1, -1):
            psdLabel = "{}".format(round(self.results[i].getParam(sweepParam), 4))
            c = scalarMap.to_rgba(np.array([self.results[i].getParam(sweepParam)]))[0]
            self.results[i].plotPSD(ax, 
                                    label=psdLabel, 
                                    title="",
                                    color=c,
                                    alpha=0.5,
                                    plotResonancePSD=plotResonancePSD)
            if showProbeArea:
                self.results[i].plotProbeArea(ax,
                                              color=c,
                                              alpha=0.3)
            if plotTonePeaks:
                self.results[i].plotTonePSDPeaks(ax, 
                                                 color=c)
            # if plotResonancePSD:
            #     self.results[i].getResonance().plotPSD(ax, 
            #                                            color=c, 
            #                                            alpha=0.5)

            ax.set_ylim(self.getMinPSDValue() * 0.5, self.getMaxPSDValue() * 5)
            # ax.set_ylim(1e-40, self.getMaxPSDValue() * 5)
            ax.set_xlabel("Frequency")
            ax.set_ylabel("PSD")

        # If there is more than 8 trackers then use a colorbar instead of a legend
        if len(self.results) < 5:
            ax.legend()
        else:
            plt.colorbar(scalarMap, ax = ax)


        plt.show()
        return

    def tablePlot(
        self, 
        axes: list[list[matplotlib.axes.Axes]],
        nrows: int,
        ncols: int,
        sweepParam: TrackerParam, 
        showProbeArea: bool = False,
        plotTonePeaks: bool = False,
        plotResonancePSD: bool = False,
    ) -> None:

        # Loop over all the axes to plot onto
        for row, rowAxes in enumerate(axes):
            for col, ax in enumerate(rowAxes):
                # Get the index for the data to plot for this row/col
                i = row * ncols + col
                tempAx = ax.twinx()
                if (i < len(self.results)):
                    psdLabel = "{}".format(round(self.results[i].getParam(sweepParam), 4))
                    # Plot it
                    self.results[i].plotPSD(ax, 
                                            label=psdLabel,
                                            color="C"+str(i))
                    if showProbeArea:
                        self.results[i].plotProbeArea(ax,
                                                      color="C"+str(i))
                    if plotTonePeaks:
                        self.results[i].plotTonePSDPeaks(ax, 
                                                         color="C"+str(i))
                    if plotResonancePSD:
                        self.results[i].getResonance().plotPSD(ax, 
                                                               color="C"+str(i), 
                                                               alpha=0.5)

                    # Set small legend and remove ticks
                    ax.set_ylim(self.getMinPSDValue() * 0.5, self.getMaxPSDValue() * 2)
                    ax.legend(fontsize="small", loc="lower left")
                    tempAx.set_xticks([])
                    tempAx.set_yticks([])

                # Set the labels for the plots
                if row == nrows - 1:
                    ax.set_xlabel('frequency')
                if (col == 0):
                    ax.set_ylabel('PSD')

        plt.show()
        return

    def plot1DPSDHeatmap(self, sweepParam: TrackerParam) -> None:

        # List of the parameters that were swept and the frequencies that the PSD is over
        sweptParameters = [result.getParam(sweepParam) for result in self.results]
        frequencies = []

        # Matrix of each PSD for each swept parameter
        PSDData = []

        # Make a matrix of the PSD's
        for result in self.results:
            frequencies, PSD = result.getPSD()
            PSDData.append(PSD)

        # Figure and axis to plot onto
        fig, ax = plt.subplots()
        fig.set_figheight(5)
        fig.set_figwidth(6)

        X,Y = np.meshgrid(frequencies, sweptParameters)
        pcolor = ax.pcolormesh(X, Y, PSDData, shading='nearest', norm=cm.LogNorm(vmin=self.getMinPSDValue(), vmax=self.getMaxPSDValue()))
        ax.set_xscale('log')
        ax.set_xbound(lower=frequencies[1], upper=frequencies[-1])
        ax.set_xlabel("Frequency")
        ax.set_ylabel(sweepParam)
        plt.colorbar(pcolor, label="PSD")
        plt.show()

        return

    def plot1DPSDArea(
        self,
        sweepParam: TrackerParam,
        gridSize: tuple[int, int] = (1, 1), 
    ) -> None:
        
        # Number of rows and columns in this plot
        nrows = gridSize[1]
        ncols = gridSize[0]

        # Figure and axis to plot onto
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, 
                                 figsize = (6.75, 2 * nrows), 
                                 sharey=True, sharex=True, 
                                 layout="tight")

        # If it is a single plot then reset the size and 
        # plot all the data onto the single plot
        if nrows == 1 and ncols == 1:
            fig.set_figwidth(6.75)
            fig.set_figheight(4)
            fig.set_figwidth(12)
            fig.set_figheight(12)
            ax = axes
            #for i in range(len(self.probeArea)):
            for i in range(len(self.results)):
                psdFloorLabel = "{:.4f}".format(self.results[i].getParam(sweepParam))
                self.results[i].plotProbeArea(ax,
                                              title="",
                                              label=psdFloorLabel,
                                              color="C" + str(i))
            plt.show()
            return

        # If there is only one row then put the axes in a sublist 
        if nrows == 1 or ncols == 1:
            axes = [axes]

        # Loop over all the axes to plot onto
        for row, rowAxes in enumerate(axes):
            for col, ax in enumerate(rowAxes):
                # Get the index for the data to plot for this row/col
                i = row * ncols + col
                tempAx = ax.twinx()
                if (i < len(self.results)):

                    # paramLabelValue = round(self.probeArea[i].getParam(sweepParam), 4)
                    psdFloorLabel = "{:.4f}".format(self.results[i].getParam(sweepParam))

                    self.results[i].plotProbeArea(ax,
                                                  title="",
                                                  label=psdFloorLabel,
                                                  color="C" + str(i))
                    ax.legend(fontsize="small")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    tempAx.set_xticks([])
                    tempAx.set_yticks([])

        plt.show()
        return

    def singlePlotProbeArea(
        self, 
        ax: matplotlib.axes.Axes, 
        sweepParam: TrackerParam, 
    ) -> None:

        for i in range(1):
            paramLabelValue = round(self.results[i].getParam(sweepParam), 4)
            psdFloorLabel = "{}".format(paramLabelValue)
            self.results[i].plotProbeArea(ax,
                                            title="",
                                            label=psdFloorLabel,
                                            color="C" + str(i))
        plt.show()
        return



