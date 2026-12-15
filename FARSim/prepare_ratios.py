"""Optional offline build step for the two shipped 0.5 ns waveform libraries."""
import hashlib
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root/p/'src') for p in ('farsim_py','farsim_waveform_py')]
from farsim_waveform.kernel_template import KernelTemplateModel

if __name__ == "__main__":
    for path in sorted((root/'farsim_waveform_py/models').glob('kernel_trace_template_model_*1999x05ns.npz')):
        model = KernelTemplateModel.load(path)
        ratios = model._compute_ratios()
        dest = path.with_suffix('.ratios.npz')
        np.savez(dest, key=model._ratio_key(), ratios=ratios,
                 digest=hashlib.sha256(ratios.tobytes()).hexdigest())
        np.testing.assert_array_equal(ratios, model._band_ratios())
        print(dest.name, len(ratios))
        del model
