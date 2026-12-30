"""Recompute the four-stem MUSDB18-HQ diagnostic from anonymized scores.csv."""
import csv
import json
from pathlib import Path

import numpy as np


MODELS = ("Small", "Medium", "Quality", "StemGenRT 0.7.0", "DeFormer-S")
STEMS = ("drums", "bass", "vocals", "other")
SEED = 43
DRAWS = 10_000


def read_scores(path):
    with path.open(newline="") as fh:
        table = list(csv.DictReader(fh))
    expected = [(str(i), name) for i in range(1, 51) for name in MODELS]
    if [(r["song"], r["model"]) for r in table] != expected:
        raise ValueError("Expected five models per song in the original row order")
    scores = np.array([[float(r[s]) if r[s] else np.nan for s in STEMS]
                       for r in table]).reshape(50, len(MODELS), len(STEMS))
    active = np.isfinite(scores[:, 0])
    if np.isinf(scores).any() or not (np.isfinite(scores) == active[:, None]).all():
        raise ValueError("Activity mismatch or infinite score")
    if active.sum(0).tolist() != [46, 47, 45, 50]:
        raise ValueError("Unexpected active counts")
    return scores


def summarize(scores):
    draws = np.random.default_rng(SEED).integers(50, size=(DRAWS, 50))
    points = np.nanmedian(scores, axis=0)
    boot = np.stack([np.nanmedian(scores[:, j][draws], axis=1)
                     for j in range(len(MODELS))], axis=1)
    if not np.isfinite(boot).all():
        raise ValueError("Incomplete resample")
    summary = {
        "metric": "Mean of active stem medians, global stereo SDR in dB",
        "songs": len(scores),
        "active": dict(zip(STEMS, np.isfinite(scores[:, 0]).sum(0).tolist())),
        "bootstrap": {"unit": "song", "draws": DRAWS, "seed": SEED,
                      "percentiles": [2.5, 97.5]},
        "models": {
            name: {"mean_db": float(row.mean()),
                   "median_db": dict(zip(STEMS, row.tolist()))}
            for name, row in zip(MODELS, points)
        },
        "comparisons": [],
    }
    pairs = [(i, j) for j in (3, 4) for i in range(3)]
    pairs.extend([(1, 0), (2, 0), (2, 1), (4, 3)])
    for i, j in pairs:
        diff = boot[:, i] - boot[:, j]
        ci = np.percentile(np.column_stack((diff, diff.mean(1))), [2.5, 97.5], axis=0)
        paired = scores[:, i] - scores[:, j]
        paired = np.column_stack((paired, np.nanmean(paired, axis=1)))
        for k, stem in enumerate((*STEMS, "overall")):
            a, b = ((points[i, k], points[j, k]) if stem != "overall"
                    else (points[i].mean(), points[j].mean()))
            song_delta = paired[:, k]
            summary["comparisons"].append({
                "model": MODELS[i], "baseline": MODELS[j], "metric": stem,
                "model_db": float(a), "baseline_db": float(b), "delta_db": float(a - b),
                "lo95_db": float(ci[0, k]), "hi95_db": float(ci[1, k]),
                "wins": int((song_delta > 0).sum()), "ties": int((song_delta == 0).sum()),
                "active": int(np.isfinite(song_delta).sum()),
                "median_song_delta_db": float(np.nanmedian(song_delta)),
            })
    return summary


def main():
    folder = Path(__file__).resolve().parent
    summary = summarize(read_scores(folder / "scores.csv"))
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (folder / "paired.csv").open("w", newline="") as fh:
        rows = summary["comparisons"]
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for model, row in summary["models"].items():
        print(model, round(row["mean_db"], 3), row["median_db"])


if __name__ == "__main__":
    main()
