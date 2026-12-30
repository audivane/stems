# audivane-stems

[Try Audivane Stems](https://audivane.app/stems/try/) · [Building Audivane Stems](https://audivane.app/research/building-audivane-stems/) · [Development notes](https://github.com/audivane/stems/blob/main/docs/development.md)

Offline stereo music source separation on CPU using the Audivane Stems 1.0 native engine. Separates 44.1 kHz stereo audio into 4 stems (`drums`, `bass`, `vocals`, `other`) or 6 stems (`drums`, `bass`, `vocals`, `guitar`, `piano`, `other`).

Runs in 32-bit float on one CPU thread per separator instance (AVX2/FMA on x86-64 when available, scalar otherwise). No PyTorch or GPU required.

## Install

Requires Python 3.10+. The Linux x86-64 wheel targets standard CPython 3.10+ with glibc 2.17 or newer. Install the release with its NumPy and SoundFile dependencies from PyPI:

```sh
python -m pip install audivane-stems
```

To install a downloaded wheel or build from this directory (requires a recent stable Rust toolchain for source builds), use one of these commands:

```sh
pip install path/to/audivane_stems-1.0.0-*.whl
```

```sh
pip install .
```

## Model folders

Audivane licenses the Small, Medium and Quality model weights under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The [weight notice](https://github.com/audivane/stems/blob/main/WEIGHTS-LICENSE.txt) gives attribution details. The software has a separate license.

For commercial use or other terms, [request permission from Audivane](https://github.com/audivane/stems/issues). Requests are public. Omit confidential details. Separate permission applies only to uses Audivane explicitly approves.

Download a complete tier folder from [Audivane/stems-v1](https://huggingface.co/Audivane/stems-v1). Weights are not bundled in the package. Point `--model` or `Separator` at a local tier folder (`small`, `medium`, or `quality`) containing `model.json` and `weights.bin`. Loading verifies `weights.bin` against the SHA-256 hash in `model.json`. With `SHA256SUMS` present, you can also check all files beforehand:

```sh
(cd ./small && sha256sum -c SHA256SUMS)
```

| Tier | Folder | Parameters | `weights.bin` | Streaming latency (44.1 kHz) |
|---|---|---:|---:|---:|
| Small | `small` | 978,303 | 5.65 MB | 128 samples (2.90 ms) |
| Medium | `medium` | 6,409,335 | 27.38 MB | 128 samples (2.90 ms) |
| Quality | `quality` | 6,409,463 | 27.38 MB | 1,024 samples (23.22 ms) |

Offline separation flushes the tail and removes model latency automatically so outputs align sample-for-sample with the input.

## Command line

```sh
audivane-stems input.wav --model ./small --output ./out --stems 6
```

- `input`: 44.1 kHz stereo audio file readable by `soundfile` (such as WAV or FLAC).
- `--model`: local tier folder containing `model.json` and `weights.bin`.
- `--output`: output directory (created if missing). Writes one 32-bit float stereo WAV per stem and prints each path. Never overwrites existing files.
- `--stems`: `4` or `6` (default: `6`).
- `--version`: print package version.

## Python API

Separate a file in one call (returns `dict[str, Path]`):

```python
from audivane_stems import separate_file

paths = separate_file("input.wav", "out", model="./small", stems=6)
```

Load a model once and separate a NumPy array (returns `dict[str, np.ndarray]` of same-length `float32` stereo arrays), or call `sep.separate_file(input_path, output_dir)` across multiple files:

```python
import soundfile
from audivane_stems import Separator

audio, sample_rate = soundfile.read("input.wav", dtype="float32", always_2d=True)
sep = Separator("./quality", stems=4)
stems = sep.separate(audio, sample_rate=sample_rate)
```

## Audio format and behavior

- **Input**: 44,100 Hz stereo, non-empty, finite samples. `separate` expects a 2D floating-point array with shape `(frames, 2)`. Other rates, channel counts, or non-finite values raise `ValueError`; non-float dtypes raise `TypeError`.
- **File I/O**: `separate_file` processes in 32,768-frame blocks and writes 32-bit float stereo WAVs (`subtype="FLOAT"`). Existing targets raise `FileExistsError`; partial files from a failed call are removed.
- **Four-stem mode**: `other` is the waveform sum of `guitar`, `piano`, and `other`.
- **State**: Each call resets stream state so tracks stay independent. Shared `Separator` instances serialize calls with an internal lock.
