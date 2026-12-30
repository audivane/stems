"""Audivane Stems offline stereo separation."""

from contextlib import ExitStack
from pathlib import Path
from threading import Lock

import numpy as np
import soundfile as sf

from ._native import HOP, Engine

__all__ = ["Separator", "separate_file"]
__version__ = "1.0.0"
_SAMPLE_RATE = 44100
_BLOCK = 256 * HOP


def _wav_format(frames: int) -> str:
    # Float stereo takes 8 bytes per frame. Reserve room for the RIFF header,
    # fact and peak chunks, then use 64-bit sizes before RIFF would wrap.
    return "RF64" if frames * 8 + 4096 >= 2**32 else "WAV"


def _validate(frames, channels, sample_rate):
    if sample_rate != _SAMPLE_RATE:
        raise ValueError("expected 44100 Hz audio")
    if channels != 2:
        raise ValueError("expected stereo audio with shape (frames, 2)")
    if frames == 0:
        raise ValueError("audio is empty")


class Separator:
    """Load a local model directory once and separate independent stereo tracks."""

    def __init__(self, model: str | Path, stems: int = 6):
        if stems not in (4, 6):
            raise ValueError("stems must be 4 or 6")
        self._engine = Engine(Path(model), stems)
        self._names = tuple(self._engine.names)
        self._lock = Lock()

    def _blocks(self, audio: np.ndarray | sf.SoundFile):
        # Keep one history across blocks. Flush the delay with silence, then
        # drop the initial latency and the padding of the final partial hop.
        self._engine.reset()
        delay = self._engine.alignment
        frames = len(audio)
        for start in range(0, frames + delay, _BLOCK):
            size = min(_BLOCK, frames + delay - start)
            count = min(size, max(0, frames - start))
            padded = np.zeros(((size + HOP - 1) // HOP * HOP, 2), dtype=np.float32)
            if isinstance(audio, sf.SoundFile):
                block = audio.read(count, dtype="float32", always_2d=True)
                if len(block) != count:
                    raise ValueError("unexpected end of audio file")
            else:
                block = audio[start : start + count]
            padded[:count] = block
            planar = padded.reshape(-1, HOP, 2).transpose(0, 2, 1).ravel()
            result = self._engine.process(planar).reshape(-1, len(self._names), 2, HOP)
            tracks = result.transpose(1, 0, 3, 2).reshape(len(self._names), -1, 2)
            yield max(0, start - delay), tracks[:, max(0, delay - start) : size]

    def separate(
        self, audio: np.ndarray, sample_rate: int = _SAMPLE_RATE
    ) -> dict[str, np.ndarray]:
        """Return float32 stereo arrays matching the input's (frames, 2) shape."""
        audio = np.asarray(audio)
        if audio.ndim != 2:
            raise ValueError("expected stereo audio with shape (frames, 2)")
        _validate(*audio.shape, sample_rate)
        if not np.issubdtype(audio.dtype, np.floating):
            raise TypeError("expected floating-point audio")
        outputs = {
            name: np.empty(audio.shape, dtype=np.float32) for name in self._names
        }
        with self._lock:
            for start, block in self._blocks(audio):
                for name, samples in zip(self._names, block):
                    outputs[name][start : start + len(samples)] = samples
        return outputs

    def separate_file(self, input: str | Path, output: str | Path) -> dict[str, Path]:
        """Write one 32-bit float WAV per stem, refusing to overwrite existing files."""
        directory = Path(output)
        paths = {name: directory / f"{name}.wav" for name in self._names}
        with sf.SoundFile(input) as audio:
            _validate(len(audio), audio.channels, audio.samplerate)
            directory.mkdir(parents=True, exist_ok=True)
            with ExitStack() as cleanup, ExitStack() as files:
                writers = []
                for path in paths.values():
                    handle = files.enter_context(path.open("xb"))
                    cleanup.callback(path.unlink, missing_ok=True)
                    writers.append(
                        files.enter_context(
                            sf.SoundFile(
                                handle,
                                mode="w",
                                samplerate=_SAMPLE_RATE,
                                channels=2,
                                format=_wav_format(len(audio)),
                                subtype="FLOAT",
                            )
                        )
                    )
                with self._lock:
                    for _, block in self._blocks(audio):
                        for writer, samples in zip(writers, block):
                            writer.write(samples)
                files.close()
                cleanup.pop_all()
        return paths


def separate_file(
    input: str | Path, output: str | Path, *, model: str | Path, stems: int = 6
) -> dict[str, Path]:
    """Separate a 44.1 kHz stereo file using a local model directory."""
    return Separator(model, stems).separate_file(input, output)
