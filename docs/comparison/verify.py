"""Recompute the recorded-panel scores and intervals from anonymous SDR rows."""

import csv
import json
import warnings
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
expected = json.loads((here / "scores.json").read_text())["recorded_subset"]
metrics = ("drums", "bass", "vocals", "guitar", "piano", "other", "fold")
panels = {key: {} for key in expected["scores"]}
with (here / "recordings.csv").open() as f:
    for row in csv.DictReader(f):
        rows = panels[row["model"]]
        idx = int(row["excerpt"])
        assert idx not in rows
        rows[idx] = [float(row[m] or "nan") for m in metrics]

draws = np.random.default_rng(48).integers(0, 18, size=(10000, 18))
estimates = {}
for model, rows in panels.items():
    assert sorted(rows) == list(range(1, 19))
    data = np.array([rows[i] for i in sorted(rows)])
    # Counts of eligible stems, with the folded output scored independently.
    counts = (
        [9, 10, 8, 0, 0, 0, 12] if model == "stemgenrt" else [9, 10, 8, 16, 15, 6, 12]
    )
    np.testing.assert_array_equal(np.isfinite(data).sum(axis=0), counts)
    score = expected["scores"][model]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice")
        medians = np.nanmedian(data, axis=0)
        boot = np.nanmedian(data[draws], axis=1)
    for i, key in enumerate(metrics):
        if counts[i]:
            assert round(medians[i], 3) == score["medians"][key]
    for layout, idx in (("four", [0, 1, 2, 6]), ("six", list(range(6)))):
        if layout == "six" and model == "stemgenrt":
            continue
        assert round(medians[idx].mean(), 3) == score[layout]
        estimates[model, layout] = boot[:, idx].mean(axis=1)

for label, row in expected["paired"].items():
    a, b = label.split(" minus ")
    layout = row["layout"]
    delta = estimates[a, layout] - estimates[b, layout]
    assert int(np.isfinite(delta).sum()) == row["valid_draws"]
    np.testing.assert_array_equal(
        np.nanpercentile(delta, [2.5, 97.5]).round(3), row["percentile95"]
    )
print("Verified recorded scores and paired intervals.")
