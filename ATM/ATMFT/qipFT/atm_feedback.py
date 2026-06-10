import numpy as np

import matplotlib.axes

from .bin_pid import BinaryPID
from .atm_dummy_pulse import ATMDummyPulse
from .feedback_method import FeedbackMethod

class ATMFeedback(FeedbackMethod):

    def __init__(
        self, 
        atmPulse: ATMDummyPulse,
        binPID: BinaryPID,
        seed: int, 
    ):
        super().__init__(1, seed)

        # Dummy pulse for the feedback
        self.atmPulse: ATMDummyPulse = atmPulse

        # Binary PID for feedback
        self.binPID: BinaryPID = binPID

        # Random number generator to use with this seed
        self.randomGenerator = np.random.default_rng(self.seed)

        return

    def getRange(self) -> float:
        return self.atmPulse.getRange()

    def getShotResult(
        self, 
        detuning: list[float],
        randomNum: float | None = None,
        iteration: int = 0, 
        guessFrequency: float = 0,
        averageFrequency: float = 0,
    ) -> tuple[int, float]:

        frequencySign = ((iteration % 2) * 2) - 1

        # Get the shot result for this single shot
        shotResult = self.getShot(detuning[0], frequencySign, randomNum)

        # Get the delta for the guess based on this result and the given controller
        deltaGuess = self.binPID.deltaGuess(shotResult, 
                                            frequencySign,
                                            guessFrequency, 
                                            averageFrequency)
        return shotResult, deltaGuess

    def getShot(
        self, 
        detuning: float,
        frequencySign: int = 0, 
        randomNum: float | None = None
    ) -> int:

        # If the frequency sign is negative then reverse the detuning
        if frequencySign <= 0:
            detuning = -detuning

        # Number to test the probability against
        testNum = randomNum if randomNum is not None else self.randomGenerator.random(1)[0]
        
        return int(testNum < self.atmPulse.outcomeProb(detuning))

    def plotDetuningResponse(
        self,
        ax: matplotlib.axes.Axes | None = None, 
        detuningRange: tuple[float, float] | None = None
    ) -> None:
        self.atmPulse.plotDetuningResponse(ax, detuningRange)
        return
    
