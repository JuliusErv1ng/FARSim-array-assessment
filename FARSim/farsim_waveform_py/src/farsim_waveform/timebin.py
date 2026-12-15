"""ZHAireS time labels are bin centres, with a forward difference for E."""
import numpy as np


def rebin_zhaires(samples, fine_ns, coarse_ns):
    """Return (2 ns field, centre index modulo four). Time is axis zero."""
    x = np.asarray(samples, float)
    f, c = np.asarray(fine_ns, float), np.asarray(coarse_ns, float)
    for t, dt in ((f, .5), (c, 2.)):
        if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all()
                or not np.allclose(np.diff(t), dt, atol=1e-7, rtol=0)):
            raise ValueError(f"Expected a uniform {dt} ns time axis")
    if len(x) != len(f):
        raise ValueError("Time and trace lengths differ")
    offset = ((c[0] - 1.) - (f[0] - .25)) / .5
    i = round(offset)
    if abs(i - offset) > 1e-6:
        raise ValueError("Coarse edges must coincide with fine edges")
    # Averaging four potential bins then differencing gives two box sums.
    q = np.zeros((4 * len(c) + 3,) + x.shape[1:])
    lo, hi = max(0, -i), min(len(q), len(x) - i)
    if hi > lo:
        q[lo:hi] = x[lo+i:hi+i]
    y = sum(w * q[j:j+4*len(c):4] for j, w in enumerate((1,2,3,4,3,2,1)))
    return y / 16., (i + 3) % 4


def geometric_arrival(theta, phi, xmax, station, ground_m=1300.):
    """Physical time in ns relative to shower-front impact at core."""
    from farsim_py.reconstruction import get_zhs_effective_refractive_index
    th, ph = np.deg2rad([theta, phi])
    d = np.linalg.norm(xmax)
    source = d * np.array([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)])
    shift = np.array([0., 0., ground_m])
    n = get_zhs_effective_refractive_index(*(source + shift), *(station + shift))
    return float((n * np.linalg.norm(source - station) - d) / .299792458)
