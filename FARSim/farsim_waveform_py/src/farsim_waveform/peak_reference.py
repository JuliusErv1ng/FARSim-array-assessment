"""Native-bin 50-200 MHz convention of the Layout2024June920 reference."""
from functools import lru_cache
import numpy as np
from scipy.fft import rfft, irfft


@lru_cache(maxsize=32)
def _weights(n, dt_ns):
    fs = 1.0 / (dt_ns * 1e-9)
    if not np.isfinite(fs) or fs < 400e6 or n < 3:
        raise ValueError("Cannot resolve the 50-200 MHz reference band")
    freq = np.fft.rfftfreq(n, d=1.0/fs)
    passed = np.flatnonzero((freq >= 50e6) & (freq <= 200e6))
    if not passed.size:
        raise ValueError("Empty reference band")
    count = max(1, round(8e6 / np.median(np.diff(freq))))
    w = np.zeros_like(freq)
    w[passed] = 1
    for i, step in ((passed[0], -1), (passed[-1], 1)):
        bins = i + step*np.arange(count)
        bins = bins[(bins >= 0) & (bins < len(w))]
        if len(bins) > 1:
            w[bins] = .5*(1 + np.cos(np.linspace(0, np.pi, len(bins))))
    return w


def reference_band(samples, time_ns):
    """Time is the last dimension. Output has the same shape as samples."""
    t = np.asarray(time_ns, float)
    s = np.asarray(samples, float)
    if t.ndim != 1 or len(t) < 3 or s.shape[-1] != len(t):
        raise ValueError("Expected samples on a matching time axis")
    dt = np.diff(t)
    if dt[0] <= 0 or not np.allclose(dt, dt[0], atol=1e-8, rtol=1e-7):
        raise ValueError("Band-referenced synthesis requires uniform sampling")
    w = _weights(len(t), float(np.median(dt)))
    return irfft(rfft(s - s.mean(axis=-1, keepdims=True))*w, n=len(t))


def peak_ratio(shape, time_ns):
    return np.max(np.abs(reference_band(shape, time_ns)), axis=-1)/np.max(np.abs(shape), axis=-1)
