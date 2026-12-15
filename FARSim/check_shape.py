"""Regression for optional 2 ns waveform modes."""
import sys
from pathlib import Path
from copy import copy
from dataclasses import replace
import numpy as np
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/a/'src') for a in ('farsim_py','farsim_waveform_py')]
from farsim_waveform import FARSimWaveformPredictor
from farsim_waveform.shape_profile import radius
p=FARSimWaveformPredictor(template='ring_shape_kernel_trace',t_axis_ns=np.arange(1024)*2.-250)
args=dict(theta_deg=72.,phi_deg=100.,energy_eev=.316)
a=p.predict_fixed_shower_points(**args,xy_m=[[0,0],[430,0]],first_bin_center_ns=[-235.,10.])
s=p.synthesizer
for u in a:
 m=u.result.metadata
 assert m['profile_mode']=='shape'
 assert np.isclose(m['native_band'],u.waveform_input.peak_uv_m)
 assert abs(m['time_shift_ns'])>0
 x=u.waveform_input
 assert radius(replace(x,particle='Proton')) is None
 assert radius(replace(x,theta_deg=77)) is None
 assert radius(replace(x,peak_reference='full')) is None
 old=copy(s);old.profile_mode=None
 for alt in [replace(x,particle='Proton'),replace(x,theta_deg=77)]:
  np.testing.assert_array_equal(s.synthesize_one(alt).trace_uv_m,old.synthesize_one(alt).trace_uv_m)
 fine=copy(s);fine.t_ns=(np.arange(1999)-499)*.5
 old.t_ns=fine.t_ns
 np.testing.assert_array_equal(fine.synthesize_one(x).trace_uv_m,old.synthesize_one(x).trace_uv_m)
override=p.predict_one(**args,x_m=0.,y_m=0.,arrival_ns=14.25,first_bin_center_ns=-235.)
assert override.result.metadata['arrival_ns']==14.25
assert override.result.metadata['time_shift_ns']==0.
print('PASS native band, explicit timing, outside domain, native 0.5 ns, batch and single')
