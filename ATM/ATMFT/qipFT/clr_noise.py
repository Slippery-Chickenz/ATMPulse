import numpy as np
import numpy.typing as npt

class ColoredNoise:

    def __init__(self, seed: int):

        self.seed = seed

        # Random class to draw from
        self.rand: np.random.Generator = np.random.default_rng(seed)

    def setSeed(self, seed: int) -> None:
        self.rand = np.random.default_rng(seed)
        return
    
    def whiteNoise(self, power: float, size: int) -> npt.NDArray[np.floating]:
        return (self.rand.random(size) * 2.0 - 1.0) * power
    
    def pinkNoise(self, power: float, size: int, dt: float) -> npt.NDArray[np.floating]:

        # Get temporary white noise to transform into pink noise
        tempWhiteNoise = self.whiteNoise(1, size)

        # Find the fft of the white noise
        whiteNoiseFFT = np.fft.rfft(tempWhiteNoise)
        
        # Compute frequency bins
        freqs = np.fft.rfftfreq(size, d=dt)
        
        # Compute scaling factors for each frequency bin to create pink noise
        # The scaling factor falls off with 1/f (pink noise)
        scale = np.zeros_like(freqs)
        scale[1:] = 1 / np.sqrt(freqs[1:])

        # Get the pink noise FFT by applying the scale to the white noise fft
        pinkNoiseFFT = whiteNoiseFFT * scale
        
        # Invert the FFT to obtain the pink noise
        pinkNoise = np.fft.irfft(pinkNoiseFFT)

        # Scale the pink noise to the maximum power specified
        pinkNoise *= power / np.max(np.abs(pinkNoise))

        return pinkNoise


