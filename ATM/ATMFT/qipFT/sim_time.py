import numpy as np
import numpy.typing as npt

class SimTimes:

    def __init__(self, numIterations: int, dt: float) -> None:

        # Number of total iterations, time between each iter and total time
        self.totalIterations: int = numIterations
        self.dt: float = dt
        self.times: npt.NDArray[np.floating] = np.array([i * self.dt for i in range(self.totalIterations)])
        return

    def getTimes(self) -> npt.NDArray[np.floating]:
        return self.times

    def getdt(self) -> float:
        return self.dt
    
    def getNumTimes(self) -> int:
        return len(self.times)
