"""Run from the package root. No external shower files required."""
import sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parent
sys.path[:0] = [str(root/p/'src') for p in ('farsim_py','farsim_waveform_py')]
from farsim_waveform import FARSimAPI, FARSimAPIConfig, PrimaryParticle
from farsim_waveform.timebin import rebin_zhaires

# Start with the potential. Compare two physically equivalent differences.
a = np.random.default_rng(8).normal(size=(132,3))
for j in range(4):
    f = np.arange(132)*.5 + .25 - j*.5 - 80.
    c = np.arange(31)*2 + 1. - 80.
    y, phase = rebin_zhaires(-np.diff(a,axis=0)/.5, f[:-1], c)
    avg = a[j:j+128].reshape(32,4,3).mean(axis=1)
    np.testing.assert_allclose(y, -np.diff(avg,axis=0)/2, atol=1e-14)
    assert phase == (j+3)%4
try:
    rebin_zhaires(a, f, c+.25)
except ValueError:
    pass
else:
    raise AssertionError("Misaligned grids accepted")
t = np.arange(1024)*2. - 250.
api = FARSimAPI(FARSimAPIConfig(t_axis_ns=t))
primary = PrimaryParticle(.316,72.,90.)
args = dict(x_m=400., y_m=120., first_bin_center_ns=-251., arrival_ns=0.)
w = api.waveform_at(primary, **args)
m = w.result.metadata
assert m['phase_index']==0
assert np.isclose(m['native_band'], w.waveform_input.peak_uv_m)
v = api.voltage_at(primary, **args)
assert np.isfinite(v.vadc_uv).all() and np.any(v.vadc_uv)
p = api._predictor_cached()
b = p.predict_fixed_shower_points(theta_deg=72.,phi_deg=90.,energy_eev=.316,
        xy_m=[[400.,120.]]*4, first_bin_center_ns=-251., arrival_ns=np.arange(4)*.5)
assert [u.result.metadata['phase_index'] for u in b]==[0,3,2,1]
np.testing.assert_allclose(w.trace_uv_m,b[0].trace_uv_m,atol=1e-7)
print("PASS potential difference, four phases, negative times, API and batch RF")
