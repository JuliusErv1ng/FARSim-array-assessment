"""Combine two independently simulated composition rates and efficiencies."""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.io import loadmat, savemat


def combine(iron, proton, iron_fraction=.5):
    if not 0 <= iron_fraction <= 1:
        raise ValueError("iron_fraction must be in [0,1]")
    arrays = []
    settings = []
    for path, mode in zip((iron, proton), ("Iron", "Proton")):
        path = Path(path)
        data = loadmat(path)
        meta = json.loads(data["summary_json"].item().item())
        if meta.get("reference_mode") != mode:
            raise ValueError(f"Expected {mode} rate output at {path}")
        record = json.loads((path.parent/"run_inputs.json").read_text(encoding="utf8"))
        opts = dict(record["resolved_options"])
        if opts.pop("reference-mode") != mode:
            raise ValueError("Input stamp and result disagree")
        settings.append((opts, record["inputs"], record["config"]["response_dir"]))
        arrays.append(data)
    if settings[0] != settings[1]:
        raise ValueError("Use paired runs with the same grid, layout, response and trigger settings")
    a,b = arrays
    result = {}
    for key in ("energy_log10_eV","energy_eev","theta_values","phi_values","l1_station_threshold_offsets_uv"):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f"Unmatched {key}")
        result[key] = a[key]
    for name in ("voltage_threshold","l1_noisy"):
        for key in ("yita_"+name, "trg_rate_"+name):
            if a[key].shape != b[key].shape or not all(np.isfinite(x[key]).all() for x in arrays):
                raise ValueError(f"Invalid {key}")
            result[key] = iron_fraction*a[key]+(1.-iron_fraction)*b[key]
    result["iron_fraction"] = iron_fraction
    result["reference_mode"] = "WeightedRates"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iron",type=Path)
    parser.add_argument("proton",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--iron-fraction",type=float,default=.5)
    args=parser.parse_args()
    result=combine(args.iron,args.proton,args.iron_fraction)
    with args.output.open("xb") as stream:
        savemat(stream,result,do_compression=True)
    for name in ("voltage_threshold","l1_noisy"):
        print(name, result["trg_rate_"+name].sum(), "per day")
