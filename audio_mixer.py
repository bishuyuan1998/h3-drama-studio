"""Self-contained FFmpeg + NumPy audio decoding, mixing, and speech-window detector."""

import subprocess
import numpy as np

FFMPEG = "ffmpeg"
RATE = 48000


def decode(path, start=None, length=None, filtered=None):
    args = [FFMPEG, "-v", "error"]
    if start is not None:
        args += ["-ss", str(start)]
    args += ["-i", str(path), "-vn"]
    if length is not None:
        args += ["-t", str(length)]
    if filtered:
        args += ["-af", filtered]
    args += ["-ar", str(RATE), "-ac", "2", "-f", "f32le", "pipe:1"]
    return np.frombuffer(subprocess.check_output(args), np.float32).reshape(-1, 2).copy()


def place(bus, source, seconds):
    where = round(RATE * seconds)
    if where < 0:
        source = source[-where:]
        where = 0
    end = min(len(bus), where + len(source))
    if end > where:
        bus[where:end] += source[: end - where]


def rms(waveform):
    return max(float(np.sqrt(np.mean(waveform ** 2))), 1e-7)


def fade(waveform, fade_in, fade_out):
    waveform = waveform.copy()
    a = min(len(waveform), round(fade_in * RATE))
    b = min(len(waveform), round(fade_out * RATE))
    if a:
        waveform[:a] *= np.linspace(0, 1, a)[:, None]
    if b:
        waveform[-b:] *= np.linspace(1, 0, b)[:, None]
    return waveform


def speech_range(waveform):
    size = RATE // 50
    mono = waveform.mean(axis=1)
    n_blk = len(mono) // size
    if n_blk == 0:
        return (0.0, len(mono) / RATE)
    energies = np.sqrt(np.mean(mono[: n_blk * size].reshape(n_blk, size) ** 2, axis=1))
    active = np.flatnonzero(energies > max(0.003, float(energies.max()) * 0.025))
    if not len(active):
        return (0.0, len(mono) / RATE)
    return (float(active[0]) * 0.02, float(active[-1] + 1) * 0.02)
