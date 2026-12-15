"""Compare indexed search and shared interpolation with the v1.1.0 operations."""
from pathlib import Path
import sys
import numpy as np
from scipy.interpolate import griddata

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / p / 'src') for p in ('farsim_py', 'farsim_waveform_py')]
from farsim_waveform.kernel_template import KernelTemplateModel
from farsim_waveform.predictor import FARSimWaveformPredictor


def check_search():
    rng = np.random.default_rng(215)
    model = KernelTemplateModel.__new__(KernelTemplateModel)
    model._search_index = None
    for n in (1, 17, 500):
        train = rng.normal(size=(n, 12))
        for mask in (np.zeros(12, bool), np.arange(12) < 2, np.ones(12, bool)):
            for k in {1, min(n, 7), n}:
                for query in rng.normal(size=(15, 12)):
                    delta = train - query
                    delta[:, mask] = 0.
                    d2 = np.sum(delta**2, axis=1)
                    ref = np.argpartition(d2, k-1)[:k]
                    idx, distances = model._neighbors(train, query, mask, k)
                    np.testing.assert_array_equal(np.sort(ref), np.sort(idx))
                    np.testing.assert_allclose(distances, d2[idx], rtol=1e-14)
    for gap in (0., 1e-14):
        train = np.array([[0.], [1.], [-1.-gap], [2.]])
        idx, _ = model._neighbors(train, np.zeros(1), np.zeros(1, bool), 2)
        np.testing.assert_array_equal(idx, np.argpartition(train[:, 0]**2, 1)[:2])


def check_ground():
    p = FARSimWaveformPredictor.__new__(FARSimWaveformPredictor)
    p._ground_cache = None
    x, y = np.meshgrid(np.arange(5.), np.arange(4.))
    values = np.stack((x*x, x*y, y*y), axis=-1)
    target = np.array([[1.2, 1.1], [1., 1.], [8., 8.], [-2., 0.]])
    def check():
        points = np.column_stack([x.ravel(), y.ravel()])
        out = p._interpolate_ground(x, y, values, target)
        for j in range(3):
            a = values[..., j].ravel()
            ref = griddata(points, a, target, method='linear')
            bad = ~np.isfinite(ref)
            ref[bad] = griddata(points, a, target[bad], method='nearest')
            np.testing.assert_array_equal(out[:, j], ref)
        return p._ground_cache[2]
    first = check()
    assert first is check()
    values[..., 0] += 1
    second = check()
    assert second is not first
    x += 0.25
    assert check() is not second


if __name__ == '__main__':
    check_search()
    check_ground()
    print('PASS exact neighbors, boundary ties, omitted features, shared XYZ, nearest fallback and cache invalidation')
