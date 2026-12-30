"""Exercise all four streaming implementations concurrently on the same signal.

Run with the Audivane Stems wheel, numpy, and onnxruntime installed.
Arguments are the directory containing small/medium/quality, then the
StemGenRT 0.7 independent.onnx file. Writes JSON to standard output.
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402  Thread limits must precede NumPy initialization.

HOP, RATE = 128, 44100
WARM, COUNT, RUNS = 128, 1024, 3
MODELS = ("stemgenrt", "small", "medium", "quality")
SG_SHA = "0a49388dd2a47986ab9a161c8764c22853b4d601c188ac052eb530f076d513c7"


def reference(path):
    import onnxruntime as ort

    assert hashlib.sha256(path.read_bytes()).hexdigest() == SG_SHA
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    meta = json.loads(
        session.get_modelmeta().custom_metadata_map["stemgenrt.experimental"]
    )
    state = {
        i.name: np.zeros(i.shape, "f4")
        for i in session.get_inputs()
        if i.name != "audio_chunk"
    }
    outputs = ["separated_chunk", *("next_" + k for k in state)]
    keys = tuple(state)

    def step(block):
        state["audio_chunk"] = block.reshape(1, 2, HOP)
        result = session.run(outputs, state)
        state.update(zip(keys, result[1:], strict=True))
        return result[0].reshape(-1)

    return step, meta["architecture"]["graph_alignment_samples"], ort.__version__


def run(model, args, sync, results):
    if model == "stemgenrt":
        step, delay, version = reference(args.onnx)
    else:
        from audivane_stems._native import Engine

        from audivane_stems import __version__ as version

        engine = Engine(args.models / model, 4)
        step, delay = engine.process, engine.alignment
    # Broadband input gives an unambiguous cross-correlation peak.
    x = np.random.default_rng(159).normal(0, 0.05, (COUNT + WARM, HOP * 2)).astype("f4")
    y = np.empty((COUNT, 4 * HOP * 2), "f4")
    times = np.empty(COUNT)
    rows = []
    for _ in range(RUNS):
        for block in x[:WARM]:
            step(block)
        sync.wait(timeout=90)
        start = time.perf_counter()
        for i, block in enumerate(x[WARM:]):
            t = time.perf_counter_ns()
            y[i] = step(block)
            times[i] = (time.perf_counter_ns() - t) / 1e6
        wall = time.perf_counter() - start
        assert (
            np.isfinite(y).all()
            and (y.reshape(COUNT, 4, -1).std(axis=(0, 2)) > 0).all()
        )
        dry = x.reshape(-1, 2, HOP)[:, 0].flatten()
        wet = y.reshape(COUNT, 4, 2, HOP).sum(axis=1)[:, 0].flatten()
        corr = np.correlate(dry[WARM * HOP - 2048 :], wet, mode="valid")
        measured = 2048 - int(corr.argmax())
        assert measured == delay, (model, measured, delay)
        rows.append(
            dict(
                seconds=round(wall, 6),
                p50_ms=round(float(np.median(times)), 5),
                p95_ms=round(float(np.percentile(times, 95)), 5),
                late_calls=int((times > HOP * 1000 / RATE).sum()),
            )
        )
    results.put((model, dict(version=version, measured_frames=measured, runs=rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("onnx", type=Path)
    args = parser.parse_args()
    ctx = mp.get_context("spawn")
    sync, results = ctx.Barrier(len(MODELS)), ctx.Queue()
    jobs = [ctx.Process(target=run, args=(m, args, sync, results)) for m in MODELS]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    assert all(job.exitcode == 0 for job in jobs)
    data = dict(results.get(timeout=5) for _ in jobs)
    print(
        json.dumps(
            dict(
                rate=RATE,
                hop=HOP,
                warmup=WARM,
                count=COUNT,
                models={m: data[m] for m in MODELS},
            ),
            indent=2,
        )
    )
