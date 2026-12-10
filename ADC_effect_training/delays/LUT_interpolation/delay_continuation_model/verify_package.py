"""Verify the shared snapshot and inference outputs without access to the LUT."""
import hashlib
import json
from pathlib import Path

import numpy as np

from spline_network import predict_network, predict_linear_continuation


root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text())
for name, expected in manifest["sha256"].items():
    actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
    assert actual == expected, f"Snapshot file changed: {name}"
model = json.loads((root / "network_model.json").read_text())
cases = json.loads((root / "reference_predictions.json").read_text())["cases"]
for allow in (False, True):
    selected = [case for case in cases if case["extrapolate"] == allow]
    delays, statuses = predict_network(model, [c["charge_e"] for c in selected],
                                       [c["threshold_e"] for c in selected], extrapolate=allow)
    expected = np.array([np.nan if c["delay_ns"] is None else c["delay_ns"] for c in selected])
    assert np.allclose(delays, expected, rtol=1e-10, atol=1e-11, equal_nan=True)
    assert statuses.tolist() == [c["status"] for c in selected]
    for case, delay, status in zip(selected, delays, statuses):
        scalar, flag = predict_network(model, case["charge_e"], case["threshold_e"], extrapolate=allow)
        assert np.isclose(scalar, delay, rtol=1e-10, atol=1e-11, equal_nan=True)
        assert str(flag) == status
print(f"Verified {len(manifest['sha256'])} snapshot files and {len(cases)} scalar/batch reference cases without the LUT.")
old_cases = json.loads((root / "continuation_v1_reference_predictions.json").read_text())["cases"]
for case in old_cases:
    args = (model, case["charge_e"], case["threshold_e"], case["extrapolate"])
    old, old_status = predict_linear_continuation(*args)
    expected = np.nan if case["delay_ns"] is None else case["delay_ns"]
    assert np.isclose(old, expected, rtol=1e-10, atol=1e-11, equal_nan=True)
    assert str(old_status) == case["status"]
    if np.isfinite(old):
        current, current_status = predict_network(*args)
        assert current == old and str(current_status) == str(old_status)
new_delay, new_status = predict_network(model, 900, 600)
assert np.isfinite(new_delay) and str(new_status) == "unvalidated_onset_bridge"
print(f"Preserved {len(old_cases)} v1 reference cases and confirmed added low-charge gap coverage.")
print("These checks confirm package consistency, not physical extrapolation accuracy.")
