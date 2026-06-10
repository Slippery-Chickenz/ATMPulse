
class BinaryPID:

    def __init__(self, minK_p: float, dynamicGainNum: int, dynamicGainRatio: float, k_i: float, k_d: float) -> None:

        # Amount to nudge the guess every iteration
        self.minK_p: float = minK_p
        self.k_p: float = minK_p
        self.k_i: float = k_i
        self.k_d: float = k_d

        # Number of over/under in a row before the gain amount is increased
        self.dynamicGainNum: int = dynamicGainNum
        self.dynamicGainRatio: float = dynamicGainRatio

        # History to use for dynamic gain (Number of times we were under or over in a row)
        self.history: int = 0
        return

    def resetK_p(self) -> None:
        self.k_p = self.minK_p
        return

    def deltaGuess(
        self, 
        shotResult: int, 
        frequencySign: int,
        guessFrequency: float, 
        averageFrequency: float,
    ) -> float:

        # Update the guess based on a PID controller
        self.dynamicGainUpdate(shotResult)
        proportionalChange = self.getProportionalGain(shotResult)
        integralChange = self.getIntegrationGain(guessFrequency, averageFrequency)
        derrivativeGain = self.getDerrivativeGain(proportionalChange + integralChange)

        deltaGuess = 0
        deltaGuess += proportionalChange
        deltaGuess += integralChange
        deltaGuess += derrivativeGain

        match frequencySign:
            case -1:
                match shotResult:
                    case 0:
                        return -deltaGuess
                    case 1:
                        return deltaGuess
            case 1:
                match shotResult:
                    case 0:
                        return deltaGuess
                    case 1:
                        return -deltaGuess

        return deltaGuess

    def dynamicGainUpdate(self, shotResult: int) -> None:

        # If the dynamic gain number is not high enough then it should not be run
        if self.dynamicGainNum <= 1:
            return

        # Update the history based on the shot result
        if ((shotResult > 0 and self.history < 0) or (shotResult < 0 and self.history > 0)):
            self.history = 0
        else:
            self.history += shotResult
        
        # If the history has been over or under for a certain amount then double the gain. Otherwise halve it
        if abs(self.history) >= self.dynamicGainNum:
            self.k_p *= self.dynamicGainRatio
        elif self.k_p != self.minK_p:
            self.k_p /= self.dynamicGainRatio
        return

    def getProportionalGain(self, shotResult: int) -> float:

        # Update the guess if we were under or over by the nudge amount
        return self.k_p#  * shotResult

    def getIntegrationGain(
        self, 
        guessFrequency: float, 
        averageGuessFrequency: float
    ) -> float:
        return self.k_i * (averageGuessFrequency - guessFrequency)

    def getDerrivativeGain(self, change: float) -> float:
        return change * self.k_d









