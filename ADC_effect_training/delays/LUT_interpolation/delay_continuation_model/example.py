"""Run the fitted delay model from any working directory; no LUT is needed."""
import json
from pathlib import Path

import numpy as np

from spline_network import predict_network


model = json.loads(Path(__file__).with_name("network_model.json").read_text())
charges = [1000, 5000, 5000, 5000, 200000]
thresholds = [600, 975, 600, 1200, 500]
delays, statuses = predict_network(model, charges, thresholds, extrapolate=True)
for charge, threshold, delay, status in zip(charges, thresholds, delays, statuses):
    print(json.dumps({"charge_e": charge, "threshold_e": threshold,
                      "delay_ns": float(delay) if np.isfinite(delay) else None,
                      "status": str(status)}, allow_nan=False))
