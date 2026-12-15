"""Three-mode integration test. No new ZHAireS runs are needed."""
import gc
import sys
import tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/p/'src') for p in ('farsim_py','farsim_waveform_py')]
from farsim_py.physics import field_library_from_cache, reference_file
from farsim_py.io_utils import load_mat_file
from farsim_waveform import FARSimAPIConfig, FARSimAPI, PrimaryParticle, ArrayTriggerConfig
from farsim_waveform.peak_reference import reference_band


def check_mode(mode, output, full):
    api = FARSimAPI(FARSimAPIConfig(reference_mode=mode, output_root=output))
    p = api._predictor_cached()
    particle = "Proton" if mode == "Proton" else "Iron"
    for th in (range(45,90) if full else [72]):
        primary = PrimaryParticle(.316, th, 45.)
        q = p.predict_fixed_shower_points(energy_eev=.316, theta_deg=th,
                                          phi_deg=45., xy_m=[[0.,0.]])[0]
        assert q.result.metadata['reference_mode'] == mode
        assert q.waveform_input.particle == particle
        band = reference_band(q.trace_uv_m.T,q.t_ns)
        np.testing.assert_allclose(np.linalg.norm(band,axis=0).max(), q.waveform_input.peak_uv_m)
        if th == 72:
            a = api.waveform_at(primary,x_m=0.,y_m=0.)
            np.testing.assert_allclose(a.trace_uv_m,q.trace_uv_m,atol=1.e-8)
            assert api.voltage_at(primary,x_m=0.,y_m=0.).peak_voltage_uv > 0
            assert api.electric_field_footprint(primary).metadata['reference_mode'] == mode
            if full:
                c=api.aperture_comparison(primary,layout='infill',
                    trigger=ArrayTriggerConfig(num_core_samples=5),
                    voltage_grid_size=3,adaptive_voltage=False,
                    l1_grid_size=3,adaptive_l1=False,noise_library_size=2)
                assert all(z is not None for z in [c.field_threshold,c.voltage_threshold,c.voltage_l1])
    print(mode, 'PASS', flush=True)


def main():
    libraries = []
    for mode in ['Iron','Proton','Mixed']:
        cache=load_mat_file(ROOT/'data'/reference_file(mode))
        assert float(cache['reference_energy_eev']) == .316
        lib = field_library_from_cache(cache,mode)
        assert lib.rq.shape==(501,45)
        libraries.append(lib)
    for k in ['rq','eg_total','ea_total','xmax_total']:
        a,b,c=[getattr(z,k) for z in libraries]
        np.testing.assert_allclose(.5*(a+b),c,rtol=1.e-11,atol=1.e-10)
    try:
        field_library_from_cache(cache,'Proton')
    except ValueError:
        pass
    else:
        raise AssertionError('incorrect mode metadata accepted')
    assert FARSimAPIConfig().reference_mode=='Mixed'
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ['Iron','Proton','Mixed']:
            check_mode(mode,Path(tmp),'--full' in sys.argv)
            gc.collect()
    print('PASS 45 zenith nodes, energy, weights, default, predictor and API')


if __name__ == '__main__':
    main()
