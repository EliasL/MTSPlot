"""Trend lines fitted to the points displayed in a campaign plot."""

from collections import defaultdict
from functools import reduce

import numpy as np


def fit_series(result, spec):
    """Fit one slope per group with a separate intercept for each plotted series."""
    model = spec.get("fit_model", "none")
    if model == "none":
        return []
    if model not in ("linear", "power"):
        raise ValueError("Choose a linear or power-law fit.")
    group_by = spec.get("fit_group", "none")
    if group_by not in ("none", "color", "gradient") or (group_by != "none" and not spec.get(group_by)):
        raise ValueError("Fit grouping requires an assigned Color or Gradient.")
    power = model == "power"
    log_x = spec.get("xscale") == "log"
    log_y = spec.get("yscale") == "log"
    if power and not (log_x and log_y):
        raise ValueError("A power-law fit requires logarithmic X and Y axes.")
    bounds = spec.get("fit_range")
    if bounds is not None:
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2 or
                any(type(v) not in (int, float) or not np.isfinite(v) for v in bounds) or bounds[0] >= bounds[1]):
            raise ValueError("Enter two increasing numbers for the fit X range.")
    traces = defaultdict(lambda: ([], []))
    for series in result["series"]:
        xs, ys = traces[series["color"], series["gradient"]]
        xs.extend(np.atleast_1d(series["x"]))
        ys.extend(np.atleast_1d(series["mean"]))
    data = {}
    for key, (xs, ys) in traces.items():
        x, y = np.asarray(xs), np.asarray(ys, dtype=float)
        if x.dtype.kind not in "iuf":
            raise ValueError("Fits require a numeric X axis.")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError("Fits require finite plotted values.")
        data[key] = x.astype(float), y
    shared = reduce(np.intersect1d, (np.unique(x) for x, _ in data.values())) if data else np.array([])
    if bounds is not None:
        shared = shared[(shared >= bounds[0]) & (shared <= bounds[1])]
    if len(shared) < 2:
        raise ValueError("A fit needs two distinct X values shared by all plotted series within the fit range.")
    grid = (np.geomspace if log_x else np.linspace)(shared[0], shared[-1], 100)
    groups = defaultdict(list)
    for (color, gradient), (x, y) in data.items():
        keep = np.isin(x, shared)
        x, y = x[keep], y[keep]
        if power:
            if np.any(x <= 0) or np.any(y <= 0):
                raise ValueError("Power-law fits require positive X and Y values.")
            x, y = np.log(x), np.log(y)
        group = {"color": color, "gradient": gradient}.get(group_by)
        groups[group].append((x, y))
    prediction_x = np.log(grid) if power else grid
    fits = []
    for group, samples in sorted(groups.items()):
        numerator = denominator = 0.0
        for x, y in samples:
            dx = x - x.mean()
            numerator += dx @ (y - y.mean())
            denominator += dx @ dx
        if not np.isfinite(denominator) or denominator <= 0:
            raise ValueError("Fit X values have insufficient numerical separation.")
        slope = numerator / denominator
        # The displayed line uses the mean intercept in the fitted coordinates.
        intercept = np.mean([y.mean() - slope * x.mean() for x, y in samples])
        predicted = intercept + slope * prediction_x
        if power:
            predicted = np.exp(predicted)
        if not np.all(np.isfinite(predicted)):
            raise ValueError("The fit produced nonfinite values. Choose a narrower fit range.")
        if log_y and np.any(predicted <= 0):
            raise ValueError("The fit predicts nonpositive Y values. Narrow the fit range or use a linear Y axis.")
        fits.append({"group": group, "slope": float(slope), "x": grid, "y": predicted})
    return fits
