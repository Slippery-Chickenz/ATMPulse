import numpy as np
import numpy.typing as npt

from .sim_time import SimTimes
from .res import Resonance

class TrackerResult:
    """
    Results from a simulated frequency tracking.

    This holds all the data used when running a simulated frequency tracking run.
    It has the ability to calculate the PSD of the frequency along with
    plotting either the PSD or the entire raw history of the tracking run.

    """
    
    def __init__(
        self, 
        times: SimTimes, 
        numShots: int,
        res: Resonance, 
    ) -> None:

        # Set the times for the results
        self.simTimes: SimTimes = times

        # Number of shots per feedback step
        self.numShots = numShots

        # Raw guess value at each iteration, Averaged guess, and filtered guess (low pass)
        self.rawGuesses: npt.NDArray[np.floating] = np.zeros(self.simTimes.getNumTimes())

        self.rollingAvgGuesses: npt.NDArray[np.floating]
        # self.rollingAvgGuesses = np.zeros(self.simTimes.getNumTimes())

        self.rollingAvgWindowSize: int = 1000

        self.filteredGuesses: npt.NDArray[np.floating]
        # self.filteredGuesses = np.zeros(self.simTimes.getNumTimes())
        self.filterRatio: float = 0.9

        # History if the guess was over or under (1 -> over : -1 -> under)
        self.binaryGuessHistory: npt.NDArray[np.floating]
        # self.binaryGuessHistory = np.zeros(self.simTimes.getNumTimes(), dtype=int)

        # History of the exact error, and integration history
        self.exactErrorHistory: npt.NDArray[np.floating]
        # self.exactErrorHistory = np.zeros(self.simTimes.getNumTimes())

        # Resonance for this result
        self.resonance: Resonance = res
        return

    def getdt(self) -> float:
        return self.simTimes.getdt()

    def getResonance(self) -> Resonance:
        return self.resonance

    def updateHistory(self, i: int, guessFrequency: float, resonantFrequency: list[float], shotResult: int) -> None:

        # Set the guess to be the current latest
        self.rawGuesses[i] = guessFrequency

        # Set the exact error for this step
        # self.exactErrorHistory[i] = guessFrequency - resonantFrequency
        #
        # self.binaryGuessHistory[i] = shotResult
        #
        # # Set the frequency for the rolling average
        # self.setRollingAvgFrequency(i)
        #
        # # Set the frequency for the low pass filter
        # self.setFilteredFrequency(i)
        return

    def setFilteredFrequency(self, i: int) -> None:
        # If we have at least one history then start doing a low pass
        if i > 0:
            self.filteredGuesses[i] = (self.rawGuesses[i] * self.filterRatio) + (self.filteredGuesses[i - 1] * (1 - self.filterRatio))
        else:
            self.filteredGuesses[i] = self.rawGuesses[i]
        return

    def setRollingAvgFrequency(self, i: int) -> None:

        # If we are over the window size of the rolling average then start tracking them
        if i >= self.rollingAvgWindowSize:
            self.rollingAvgGuesses[i] = np.average(self.rawGuesses[i-self.rollingAvgWindowSize:i+1])
        elif i == 0:
            self.rollingAvgGuesses[i] = self.rawGuesses[0]
        else:
            self.rollingAvgGuesses[i] = np.average(self.rawGuesses[:i])
        return

    def getAvgErrorSize(self, data: str = "RawGuess") -> float:
        if data == "RawGuess":
            return np.average(np.abs(self.exactErrorHistory), 0)
        if data == "Filtered":
            return np.average(np.abs(self.filteredGuesses - self.resonance.noisyResonance), 0)
        if data == "AveragedGuess":
            return np.average(np.abs(self.rollingAvgGuesses - self.resonance.noisyResonance), 0)
        return 0

    def getFinalError(self) -> float:
        return self.exactErrorHistory[-1]

    def getMaxDetuning(self) -> float:
        return max(self.rawGuesses + self.resonance.noisyResonance)
    def getMinDetuning(self) -> float:
        return min(self.rawGuesses + self.resonance.noisyResonance)

    def getData(
        self, 
        dataType: str, 
        dataRange: tuple[int, int] = (0, -1)
    ) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating] | npt.NDArray[np.integer]]:
        trackerData = [self.simTimes.getTimes()[dataRange[0]:dataRange[1]]]
        match dataType:
            case "NoisyResonance":
                return (self.resonance.getTimes()[dataRange[0] * self.numShots:(dataRange[1] - 1) * self.numShots], 
                        self.resonance.getResonances()[dataRange[0] * self.numShots:(dataRange[1] - 1) * self.numShots])
            case "RawGuess":
                trackerData.append(self.rawGuesses[dataRange[0]:dataRange[1]])
            case "AveragedGuess":
                trackerData.append(self.rollingAvgGuesses[dataRange[0]:dataRange[1]])
            case "BinaryGuess":
                trackerData.append(self.binaryGuessHistory[dataRange[0]:dataRange[1]])
            case "ExactError":
                trackerData.append(self.exactErrorHistory[dataRange[0]:dataRange[1]])
            case "Filtered":
                trackerData.append(self.filteredGuesses[dataRange[0]:dataRange[1]])
        return (trackerData[0], trackerData[1])

