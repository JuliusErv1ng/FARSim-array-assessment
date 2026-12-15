"""Regression tests on the shipped caches and NPZ files. Run from the package root."""
import sys
from pathlib import Path
from dataclasses import replace
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/p/'src') for p in ('farsim_py','farsim_waveform_py')]
from farsim_waveform import FARSimAPI, PrimaryParticle, FARSimWaveformPredictor
from farsim_waveform.peak_reference import reference_band
from farsim_py.physics import energy_amplitude_scale

def check(pred, ref):
    target=pred.waveform_input.peak_uv_m
    assert pred.result.metadata['peak_reference']==ref
    y=pred.trace_uv_m
    if ref=='50_200':
        y=reference_band(y.T,pred.t_ns).T
    observed=np.linalg.norm(y,axis=1).max()
    assert np.isclose(observed,target,rtol=1e-10,atol=1e-9), (observed,target)
    return abs(observed-target)/target

def main():
    api=FARSimAPI()
    primary=PrimaryParticle(.316,72.,90.)
    p=api._predictor_cached()
    xy=np.array([[100.,200.],[-450.,125.],[220.,-720.],[1400.,-380.]])
    errors=[]
    for phi in (45.,90.,180.):
        common=dict(theta_deg=72.,phi_deg=phi,xy_m=xy)
        a=p.predict_fixed_shower_points(energy_eev=.316,**common)
        for e in (.1,1.,3.):
            b=p.predict_fixed_shower_points(energy_eev=e,**common)
            for first,second in zip(a,b):
                errors.append(check(second,'50_200'))
                np.testing.assert_allclose(second.trace_uv_m,first.trace_uv_m*energy_amplitude_scale(e),rtol=1e-9,atol=1e-9)
        single=api.waveform_at(replace(primary,phi_deg=phi),x_m=100,y_m=200)
        errors.append(check(single,'50_200'))
        np.testing.assert_allclose(a[0].trace_uv_m,single.trace_uv_m,atol=1e-9)
    x=single.waveform_input
    for phi in (45.,45.01,90.,180.):
        np.testing.assert_allclose(p.synthesizer.synthesize_one(replace(x,phi_deg=phi)).trace_uv_m,single.trace_uv_m)
    axis=(np.arange(4096)-500)*.5
    errors.append(check(p.predict_one(energy_eev=1.,theta_deg=72.,phi_deg=90.,x_m=100,y_m=200,t_axis_ns=axis),'50_200'))
    print('Band peak closure:',len(errors),'cases, max relative error',max(errors),flush=True)
    print('Single/batch, energy scaling, azimuth mask and custom axis PASS',flush=True)
    raw=FARSimWaveformPredictor(template='ring_blend_kernel_trace',position_efield_cache=ROOT/'data/position&efield_raw_unfiltered.mat',t_axis_ns=axis)
    one=raw.predict_one(energy_eev=1.,theta_deg=72.,phi_deg=90.,x_m=100,y_m=200)
    print('Raw peak relative error',check(one,'full'),flush=True)
    out=api.voltage_at(primary,x_m=100,y_m=200)
    assert np.isfinite(out.vadc_uv).all() and out.peak_voltage_uv>0
    print('Noiseless native voltage PASS, max component (uV)',out.peak_voltage_uv)
if __name__=='__main__':
    main()
