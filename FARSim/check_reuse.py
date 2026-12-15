"""Regression checks for reuse of waveform ratios and L1 preprocessing."""
import sys
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import numpy as np
root = Path(__file__).resolve().parent
sys.path[:0] = [str(root/p/'src') for p in ('farsim_py','farsim_waveform_py')]
from farsim_waveform.kernel_template import KernelTemplateModel
from farsim_waveform.voltage_trigger import AERAVoltageTriggerConfig, aera_voltage_trigger, station_triggers

def check():
    rng = np.random.default_rng(1215)
    t = np.arange(666)*1.5
    thresholds = [(0.,0.),(4500.,3000.),(6540.,4360.),(6540.,4360.),(8000.,4000.)]
    n = hits = 0
    for logic in ('or','and'):
        for channels in (None, 0, (0,1)):
            for baseline in ('median','mean','none'):
                for polarity in ('absolute','negative','positive'):
                    cfg = AERAVoltageTriggerConfig(channel_logic=logic, trigger_channel=channels,
                                                  baseline=baseline, polarity=polarity)
                    for _ in range(6):
                        v = rng.normal(0, 280, (len(t),3))
                        v[200:225] += rng.normal(0, 4900, (25,3))
                        result = station_triggers(t, v, cfg, thresholds)
                        expected = [aera_voltage_trigger(t, v, replace(cfg, threshold_t1_uv=x,
                                    threshold_t2_uv=y)).triggered for x,y in thresholds]
                        np.testing.assert_array_equal(result, expected)
                        hits += result.sum()
                        n += len(result)
    assert 0 < hits < n
    print('L1 PASS', n, hits)
    files = sorted((root/'farsim_waveform_py/models').glob('kernel_trace_template_model_*1999x05ns.npz'))
    assert len(files) == 2
    for path in files:
        model = KernelTemplateModel.load(path)
        with patch.object(KernelTemplateModel, '_compute_ratios', side_effect=AssertionError('cache miss')):
            cached = model._band_ratios()
        np.testing.assert_array_equal(cached, model._compute_ratios())
        subset = replace(model, train_shapes=model.train_shapes[:2])
        np.testing.assert_array_equal(subset._band_ratios(), subset._compute_ratios())
        print(path.name, 'PASS')
        del model, subset

if __name__ == '__main__':
    check()
