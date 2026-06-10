import numpy as np

from tqdm import tqdm

from .sim_time import SimTimes
from .tracker_result import TrackerResult
from .res import Resonance
from .feedback_method import FeedbackMethod

class FrequencyTracker:

    def __init__(
        self, 
        feedbackMethod: FeedbackMethod, 
        resonance: Resonance, 
        startingGuess: float
    ) -> None:

        # Set the feedback method to use
        self.feedbackMethod: FeedbackMethod = feedbackMethod

        # Set the resonance values to use
        self.resonance: Resonance = resonance

        # Times used in the tracker simulation
        self.simTimes: SimTimes = SimTimes(int(self.resonance.getNumIterations() / self.feedbackMethod.getNumShots()),
                                                  self.resonance.getdt() * self.feedbackMethod.getNumShots())

        # Get the random shot values for each iteration
        self.randomShotValues = np.random.default_rng(42).random(self.simTimes.getNumTimes())

        # Starting guess for the sim
        self.startingGuess: float = startingGuess
        return

    def setFeedbackMethod(self, newMethod: FeedbackMethod) -> None:
        self.feedbackMethod = newMethod
        return
    
    def runSimulation(
        self, 
        # result: TrackerResult | None = None, 
        progressBar: bool = True
    ) -> TrackerResult:

        # Set the starting guess and the integrated guess history
        guess = self.startingGuess

        # Hold the results from the simulation
        trackerResult: TrackerResult = TrackerResult(self.simTimes, 
                                                     self.feedbackMethod.getNumShots(),
                                                     self.resonance)

        resValuesPerShot: int = self.feedbackMethod.getNumShots()

        # Loop over each of the tracking runs
        for i in tqdm(range(self.simTimes.getNumTimes()), disable=not progressBar):

            # Start and ending resonance indicies to get
            start = i * resValuesPerShot
            end = start + resValuesPerShot

            # Add white noise to the resonant frequency and update the system
            resonantFrequency = self.resonance.getResonances((start, end)).tolist()

            shotResult, deltaGuess = self.feedbackMethod.getShotResult([guess - resFreq for resFreq in resonantFrequency],
                                                                       self.randomShotValues[i],
                                                                       i, 
                                                                       guess,
                                                                       0)
                                                                       # trackerResult.rollingAvgGuesses[i])

            trackerResult.updateHistory(i, guess, resonantFrequency, shotResult)
            guess += deltaGuess

        return trackerResult


