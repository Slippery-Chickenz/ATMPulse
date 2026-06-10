import numpy as np

class FeedbackMethod:
    
    def __init__(
        self, 
        numShots: int,
        seed: int,
    ) -> None:

        # Number of shots per feedback method
        self.numShots: int = numShots

        # Seed for the random numbers
        self.seed: int = seed

        # Random number generator to use with this seed
        self.randomGenerator = np.random.default_rng(self.seed)
        return

    def getShotResult(
        self, 
        detuning: list[float],
        randomNum: float | None = None,
        iteration: int = 0, 
        guessFrequency: float = 0,
        averageFrequency: float = 0,
    ) -> tuple[int, float]:
        raise NotImplementedError("Not implemented by called class.")

    # Get the number of resonance values per feedback iteration
    def getNumShots(self) -> int:
        return self.numShots
