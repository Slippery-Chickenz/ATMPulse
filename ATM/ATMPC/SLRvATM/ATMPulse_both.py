import numpy as np
from scipy.optimize import root_scalar

class ATMPulse:

    def __init__(self, pulseLen, riseLen, fallLen,
                       ampMax, freqMax,
                       riseGrad, fallGrad,
                       riseFunc, fallFunc,
                       amp_noise_array=None,
                       noise_mode='additive'):
        """
        amp_noise_array: optional array of length matching amplitudeData to add to amplitude
        """
        self.pulseLen = pulseLen
        self.riseLen = riseLen
        self.fallLen = fallLen
        self.midLen = max(0.0, self.pulseLen - self.riseLen - self.fallLen)

        self.ampMax = ampMax
        self.freqMax = freqMax

        self.riseGrad = (self.ampMax / self.riseLen * riseGrad) if self.riseLen > 0 else 0.0
        self.fallGrad = (self.ampMax / self.fallLen * fallGrad) if self.fallLen > 0 else 0.0
        self.riseB = 0.0
        self.fallB = 0.0

        def InvFunc(func):
            if func is np.sinh:
                return np.arcsinh
            elif func is np.tan:
                return np.arctan
            else:
                raise ValueError("Unsupported function")

        self.riseFunc = riseFunc
        self.riseInvFunc = InvFunc(riseFunc)
        self.fallFunc = fallFunc
        self.fallInvFunc = InvFunc(fallFunc)

        self.dt = 1 / (4 * np.pi * self.freqMax) if self.freqMax > 0 else 1e-6
        self.amp_noise_array = amp_noise_array
        self.noise_mode = noise_mode  # 'additive' or 'multiplicative'

        self.createPulse()

    @staticmethod
    def equation(b, A, t, d0, func):
        if d0 == 0:
            return np.inf
        return b - func(A * b / d0) / t

    @staticmethod
    def solveB(A, t, d0, func):
        if d0 == 0 or t == 0:
            return None
        upB = 15
        lowB = 1e-10
        lowF = ATMPulse.equation(lowB, A, t, d0, func)
        highF = ATMPulse.equation(upB, A, t, d0, func)
        if np.isnan(lowF) or np.isnan(highF):
            return None
        if lowF * highF > 0:
            return None
        sol = root_scalar(ATMPulse.equation, args=(A, t, d0, func),
                          bracket=(lowB, upB), method='brentq')
        return sol.root if sol.converged else None

    @staticmethod
    def solveA(b, d0):
        return d0 / b

    def createPulse(self):
        riseTimeArray = np.arange(0, self.riseLen, self.dt) if self.riseLen > 0 else np.array([])
        midTimeArray  = np.arange(0, self.midLen,  self.dt) if self.midLen  > 0 else np.array([])
        fallTimeArray = np.arange(0, self.fallLen, self.dt) if self.fallLen > 0 else np.array([])

        if self.riseLen > 0:
            self.riseB = ATMPulse.solveB(self.ampMax, self.riseLen, self.riseGrad, self.riseInvFunc)
            riseA = ATMPulse.solveA(self.riseB, self.riseGrad) if self.riseB else 0
            self.amplitudeRise = riseA * self.riseFunc(self.riseB * riseTimeArray)
        else:
            self.amplitudeRise = np.array([])

        midArray = np.full_like(midTimeArray, self.ampMax)

        if self.fallLen > 0:
            self.fallB = ATMPulse.solveB(self.ampMax, self.fallLen, self.fallGrad, self.fallInvFunc)
            fallA = ATMPulse.solveA(self.fallB, self.fallGrad) if self.fallB else 0
            self.amplitudeFall = fallA * self.fallFunc(self.fallB * fallTimeArray)[::-1]
        else:
            self.amplitudeFall = np.array([])

        self.amplitudeData = np.concatenate([self.amplitudeRise, midArray, self.amplitudeFall])

        # Apply optional Rabi noise
        if self.amp_noise_array is not None:
            noise = self.amp_noise_array[:len(self.amplitudeData)]
            if len(noise) < len(self.amplitudeData):
                noise = np.pad(noise, (0, len(self.amplitudeData) - len(noise)))
            if self.noise_mode == 'multiplicative':
                noisy_amp = self.amplitudeData * (1.0 + noise)
            else:  # additive
                noisy_amp = self.amplitudeData + noise
            noisy_amp = np.clip(noisy_amp, 0, None)
        else:
            noisy_amp = self.amplitudeData

        # FM Frame
        highArray   = np.full_like(riseTimeArray, self.freqMax)
        changeArray = (-self.freqMax / self.midLen * midTimeArray + self.freqMax) if self.midLen > 0 else np.array([])
        lowArray    = np.zeros_like(fallTimeArray)

        self.frequencyDataRight = np.concatenate([highArray, changeArray, lowArray])
        self.frequencyDataLeft  = -self.frequencyDataRight

        if len(self.frequencyDataRight) == 0 or len(noisy_amp) == 0:
            self.pulseDataRightReal = self.pulseDataRightImag = np.array([])
            self.pulseDataLeftReal  = self.pulseDataLeftImag  = np.array([])
            return

        frequencyIntegralRight = np.cumsum(self.frequencyDataRight) * self.dt
        frequencyIntegralLeft  = np.cumsum(self.frequencyDataLeft)  * self.dt
        frequencyIntegralRight -= frequencyIntegralRight[-1]
        frequencyIntegralLeft  -= frequencyIntegralLeft[-1]

        pulseDataRight = noisy_amp * np.exp(-2j * np.pi * frequencyIntegralRight)
        pulseDataLeft  = noisy_amp * np.exp(-2j * np.pi * frequencyIntegralLeft)

        self.pulseDataRightReal = np.real(pulseDataRight)
        self.pulseDataRightImag = np.imag(pulseDataRight)
        self.pulseDataLeftReal  = np.real(pulseDataLeft)
        self.pulseDataLeftImag  = np.imag(pulseDataLeft)
