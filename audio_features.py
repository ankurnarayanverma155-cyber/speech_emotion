"""Convert WAV speech to frame-level MFCCs and related features."""
from functools import lru_cache
from math import gcd

import numpy as np
from scipy import fft, signal
from scipy.io import wavfile

SAMPLE_RATE = 16000
FRAME = 400
HOP = 160
FFT_SIZE = 512
N_MELS = 40
N_MFCC = 18
MAX_FRAMES = 400
N_FEATURES = 3 * N_MFCC + 2


def load_wav(source):
    rate, samples = wavfile.read(source)
    if not len(samples):
        raise ValueError("WAV contains no audio samples.")
    if samples.dtype.kind == "u":
        midpoint = (np.iinfo(samples.dtype).max + 1) / 2
        audio = (samples.astype(np.float32) - midpoint) / midpoint
    elif samples.dtype.kind == "i":
        audio = samples.astype(np.float32) / (-np.iinfo(samples.dtype).min)
    else:
        audio = samples.astype(np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if not np.isfinite(audio).all():
        raise ValueError("WAV contains invalid samples.")
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        audio = signal.resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor)
    return audio


@lru_cache(maxsize=1)
def mel_filters():
    def mel(frequency):
        return 2595 * np.log10(1 + frequency / 700)

    mel_points = np.linspace(mel(30), mel(SAMPLE_RATE / 2), N_MELS + 2)
    boundaries = 700 * (10 ** (mel_points / 2595) - 1)
    frequencies = np.fft.rfftfreq(FFT_SIZE, 1 / SAMPLE_RATE)
    left, center, right = boundaries[:-2], boundaries[1:-1], boundaries[2:]
    rises = (frequencies[None, :] - left[:, None]) / (center - left)[:, None]
    falls = (right[:, None] - frequencies[None, :]) / (right - center)[:, None]
    return np.maximum(0, np.minimum(rises, falls)).astype(np.float32)


def extract_features(audio):
    peak = np.max(np.abs(audio))
    if peak <= 1e-6:
        raise ValueError("No audible speech signal found in this WAV.")
    active = np.flatnonzero(np.abs(audio) >= peak * 0.025)
    context = SAMPLE_RATE // 10
    audio = audio[max(0, active[0] - context):active[-1] + context + 1] / peak
    min_samples = FRAME + 8 * HOP
    max_samples = FRAME + (MAX_FRAMES - 1) * HOP
    if len(audio) > max_samples:
        start = (len(audio) - max_samples) // 2
        audio = audio[start:start + max_samples]
    elif len(audio) < min_samples:
        audio = np.pad(audio, (0, min_samples - len(audio)))

    frames = np.lib.stride_tricks.sliding_window_view(audio, FRAME)[::HOP]
    spectrum = fft.rfft(frames * np.hanning(FRAME).astype(np.float32), n=FFT_SIZE)
    mel_energy = (np.abs(spectrum) ** 2) @ mel_filters().T
    mfcc = fft.dct(np.log(np.maximum(mel_energy, 1e-8)), type=2, axis=1, norm="ortho")[:, :N_MFCC]
    delta = signal.savgol_filter(mfcc, 9, 2, deriv=1, axis=0, mode="nearest")
    acceleration = signal.savgol_filter(mfcc, 9, 2, deriv=2, axis=0, mode="nearest")
    log_rms = np.log(np.maximum(np.sqrt(np.mean(frames ** 2, axis=1)), 1e-6))
    zero_crossings = np.mean(np.diff(np.signbit(frames), axis=1), axis=1)
    features = np.column_stack([mfcc, delta, acceleration, log_rms, zero_crossings])
    return features.astype(np.float32)
