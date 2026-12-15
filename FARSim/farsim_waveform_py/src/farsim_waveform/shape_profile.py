"""Empirical corrections from paired 2 ns iron showers. No ADC input."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=1)
def profile():
    data = json.loads(Path(__file__).with_name('profile.json').read_text())
    return {k: np.asarray(v) for k, v in data.items()}


def radius(item):
    if (item.particle.lower() != 'iron' or not 68 <= item.theta_deg <= 76
            or item.off_axis_deg is None or item.peak_reference != '50_200'):
        return None
    ref = item.off_axis_deg - item.delta_psi_deg
    if ref <= 0:
        return None
    r = item.off_axis_deg / ref
    return r if 0 <= r < 2.2 else None


def time_shift(r):
    if r is None:
        return 0.
    a, b, c = profile()['timing']
    return float((a + b*r*r + c*max(r-1., 0.)) * np.clip((2.2-r)/.2, 0., 1.))


def reshape_pulse(shape, r):
    """Adjust smooth spectral slope and phase before native peak normalization."""
    if r is None or r >= 2.:
        return shape
    p = profile()
    nodes = p['nodes']
    i = int(np.clip(np.searchsorted(nodes, r), 1, len(nodes)-1))
    w = np.clip((r-nodes[i-1])/(nodes[i]-nodes[i-1]), 0., 1.)
    coeff = (1-w)*p['correction'][i-1] + w*p['correction'][i]
    f = np.fft.rfftfreq(len(shape), .0005)
    knots = np.r_[0., p['frequency'], 260.]
    log_h = np.interp(f, knots, np.r_[0., coeff[:,0]+1j*coeff[:,1], 0.])
    h = np.exp(log_h*np.clip((2.-r)/.10, 0., 1.))
    pulse = np.fft.irfft(np.fft.rfft(shape)*h, n=len(shape))
    return pulse / max(np.max(abs(pulse)), 1.e-20)
