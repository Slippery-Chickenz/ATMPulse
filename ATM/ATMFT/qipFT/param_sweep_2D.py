import matplotlib.pyplot as plt

from tqdm import tqdm

from .tracker_analyzer import TrackerAnalyzer

from .tracker_params import ParamDict, TrackerParam
from .param_sweep_1D import ParameterSweep1D

from typing import Literal, Mapping

class ParameterSweep2D:
    """
    Holds all data about sweeping frequency tracking parameters in two dimensions.
    """

    def __init__(
        self, 
        sweepParamXVals: Mapping[TrackerParam, list[float] | list[list[float]]],
        sweepParamYVals: Mapping[TrackerParam, list[float] | list[list[float]]],
        params: dict[TrackerParam, float | list[float]] | dict[TrackerParam, float] = {}
    ) -> None:
        """
        Initalize a 2D sweep instance based on the X and Y sweep parameters
        """

        # Params to be kept constant over the sweep
        self.params: ParamDict = dict(params)

        # Parameters being swept over in either dimension
        self.sweepParamXVals: dict[TrackerParam, list[float] | list[list[float]]]
        self.sweepParamXVals = dict(sweepParamXVals)
        self.sweepParamYVals: dict[TrackerParam, list[float] | list[list[float]]]
        self.sweepParamYVals = dict(sweepParamYVals)

        # Length of the sweep in each dimension
        self.sweepSizeX = len(next(iter(sweepParamXVals.values())))
        self.sweepSizeY = len(next(iter(sweepParamYVals.values())))

        # Make sure all the lists in the sweep params are the same length
        for sweepParam in sweepParamXVals:
            if len(sweepParamXVals[sweepParam]) != self.sweepSizeX:
                raise ValueError("All swept parameters in the X direction "
                                 "should sweep over the same number of values")
        for sweepParam in sweepParamYVals:
            if len(sweepParamYVals[sweepParam]) != self.sweepSizeY:
                raise ValueError("All swept parameters in the Y direction "
                                 "should sweep over the same number of values")

        # Hold all the frequency tracker results when sweeping
        self.results: list[list[TrackerAnalyzer]] = []
        return

    def getMinPSDValue(self) -> float:
        return min(r.getMinPSDValue() for rs in self.results for r in rs)
    def getMaxPSDValue(self) -> float:
        return max(r.getMaxPSDValue() for rs in self.results for r in rs)

    def perform2DSweep(
        self, 
        progressBar: bool = True,
        startingPoints:  float | None = None,
        # probeArea: bool = False
    ) -> None:

        # Loop over the size of the sweep param
        for i in tqdm(range(self.sweepSizeY), disable=not progressBar):

            # Set the sweep parameters for this run
            for sweepParam in self.sweepParamYVals:
                self.params[sweepParam] = self.sweepParamYVals[sweepParam][i]

            # Create a 1D sweep to do the x direction
            paramSweepX = ParameterSweep1D(self.sweepParamXVals, self.params)

            # Perform the sweep and append the results to our results
            paramSweepX.perform1DSweep(progressBar=True, startingPoints=startingPoints , multiThread=True)
            self.results.append(paramSweepX.getResults())

        return

    def plot2DPSD(
        self,
        sweepParamX: TrackerParam,
        sweepParamY: TrackerParam,
        shareX: bool | Literal['col', 'row'] = True, 
        shareY: bool | Literal['col', 'row'] = True, 
        scaling: Literal["loglog", "logx", "logy", "normal"] = "loglog", 
        onlyTones: bool = False,
        plotResonancePSD: bool = False
    ) -> None:

        # Number of rows and columns in this plot
        nrows = len(self.results)
        ncols = len(self.results[0])

        # Make sure there are at least 2 values swept in each direction 
        # If not then they should use 1D sweep
        if nrows <= 1 or ncols <= 1:
            raise ValueError("Sweep at least 2 values in each direction or use 1D Sweep")

        # Figure and axis to plot onto
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, 
                                 sharey=shareY, sharex=shareX, 
                                 layout="tight")
        fig.set_figwidth(3 * ncols)
        fig.set_figheight(3 * nrows)

        # Set the x labels for the figure
        fig.supxlabel(str(sweepParamX))
        paramXLabels = [
            "{:.4f}".format(self.results[0][i].getParam(sweepParamX)) 
            for i in range(len(self.results[0]))
        ]

        # Set the y labels for the figure
        fig.supylabel(sweepParamY)
        paramYLabels = [
            "{:.4f}".format(self.results[i][0].getParam(sweepParamY)) 
            for i in range(len(self.results))
        ]

        # Loop over all the axes to plot onto
        for row, rowAxes in enumerate(axes):
            for col, ax in enumerate(rowAxes):

                result = self.results[len(self.results) - row - 1][col]
                if not onlyTones:
                    result.plotPSD(ax, scaling=scaling, color="C0")
                else:
                    result.plotTonePSDPeaks(ax, scaling=scaling)

                if plotResonancePSD:
                    result.getResonance().plotPSD(ax,
                                                  color="C1",
                                                  scaling=scaling,
                                                  alpha=0.5)

                ax.set_ylim(self.getMinPSDValue() * 0.5, self.getMaxPSDValue() * 2)
                # Remove tick marks on the axes
                ax.set_xticks([])
                ax.set_yticks([])

                # Set the labels for the plots
                if row == nrows - 1:
                    ax.set_xlabel("{}".format(paramXLabels[col]))
                if (col == 0):
                    ax.set_ylabel("{}".format(paramYLabels[len(self.results) - row - 1]))

        plt.show()
        return
