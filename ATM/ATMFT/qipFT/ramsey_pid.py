
class RamseyPID:

    def __init__(self, k_p: float, k_i: float, k_d: float) -> None:

        # Amount to nudge the guess every iteration
        self.k_p: float = k_p
        self.k_i: float = k_i
        self.k_d: float = k_d
        return

    def deltaGuess(
        self, 
        shotDetuning: float, 
    ) -> float:

        # Update the guess based on a PID controller
        proportionalChange = self.getProportionalGain(shotDetuning)
        integralChange = self.getIntegrationGain(shotDetuning)
        derrivativeGain = self.getDerrivativeGain(proportionalChange + integralChange)

        deltaGuess = 0
        deltaGuess += proportionalChange
        deltaGuess += integralChange
        deltaGuess += derrivativeGain

        return deltaGuess

    def getProportionalGain(self, shotDetuning: float) -> float:
        # Update the guess if we were under or over by the nudge amount
        return self.k_p * shotDetuning

    def getIntegrationGain(
        self, 
        shotResult: float,
    ) -> float:
        return self.k_i

    def getDerrivativeGain(self, change: float) -> float:
        return change * self.k_d









