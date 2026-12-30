"""Installed-package tests. Set AUDIVANE_STEMS_FIXTURES for model parity."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audivane_stems import Separator, separate_file

SIX = ("drums", "bass", "vocals", "guitar", "piano", "other")
FOUR = ("drums", "bass", "vocals", "other")


@pytest.fixture(scope="module")
def fixtures():
    path = os.environ.get("AUDIVANE_STEMS_FIXTURES")
    if not path:
        pytest.skip("set AUDIVANE_STEMS_FIXTURES to the long fixture root")
    return Path(path)


def test_invalid_model(tmp_path):
    with pytest.raises(ValueError, match="4 or 6"):
        Separator(tmp_path, stems=5)
    with pytest.raises(FileNotFoundError, match="model.json"):
        Separator(tmp_path)
    (tmp_path / "model.json").write_bytes(b" " * 65537)
    with pytest.raises(ValueError, match="too large"):
        Separator(tmp_path)
    (tmp_path / "model.json").write_bytes(b"{}")
    (tmp_path / "weights.bin").write_bytes(b"")
    with pytest.raises(ValueError):
        Separator(tmp_path)


def test_corrupt_payload(tmp_path, fixtures):
    shutil.copyfile(fixtures / "long-small/model.json", tmp_path / "model.json")
    (tmp_path / "weights.bin").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        Separator(tmp_path)


@pytest.mark.parametrize(
    "tier,delay", [("small", 128), ("medium", 128), ("quality", 1024)]
)
def test_reference(fixtures, tier, delay):
    model = fixtures / f"long-{tier}"
    audio = np.fromfile(model / "input.f32", "<f4").reshape(-1, 2, 128)
    audio = audio.transpose(0, 2, 1).reshape(-1, 2)
    expected = np.fromfile(model / "expected.f32", "<f4").reshape(-1, 6, 2, 128)
    result = Separator(model).separate(audio)
    assert tuple(result) == SIX
    for i, (name, track) in enumerate(result.items()):
        assert track.shape == audio.shape and track.dtype == np.float32
        assert np.isfinite(track).all()
        # The reference contains the raw delay with no tail flush.
        want = (
            expected[:, i].transpose(0, 2, 1).reshape(-1, 2)[delay:].astype(np.float64)
        )
        error = want - track[:-delay]
        snr = 10 * np.log10(np.sum(want**2) / max(np.sum(error**2), 1e-30))
        print(f"{tier} {name} {snr:.2f} dB")
        assert snr >= 90

    four = Separator(model, stems=4).separate(audio)
    assert tuple(four) == FOUR
    for name in FOUR[:3]:
        np.testing.assert_array_equal(four[name], result[name])
    np.testing.assert_array_equal(
        four["other"], result["guitar"] + result["piano"] + result["other"]
    )


@pytest.mark.parametrize("tier", ["small", "quality"])
def test_reset_and_flush(fixtures, tier):
    sep = Separator(fixtures / f"long-{tier}")
    rng = np.random.default_rng(5)
    for frames in (1, 127, 128, 129, 1024, 1025, 32767, 32768, 32769):
        audio = rng.normal(0, 0.1, (frames, 2))[:, ::-1]
        actual = sep.separate(audio)
        padded = sep.separate(np.pad(audio, ((0, 2048), (0, 0))))
        for name in SIX:
            np.testing.assert_array_equal(actual[name], padded[name][:frames])
        assert any(np.any(track[-1]) for track in actual.values())


def test_invalid_audio(fixtures, tmp_path):
    model = fixtures / "long-small"
    sep = Separator(model)
    for shape in ((3,), (3, 1), (3, 3), (0, 2)):
        with pytest.raises(ValueError):
            sep.separate(np.zeros(shape))
    with pytest.raises(TypeError):
        sep.separate(np.zeros((12, 2), dtype=np.int16))
    with pytest.raises(ValueError, match="44100"):
        sep.separate(np.zeros((12, 2)), 48000)
    for value in (np.nan, np.inf):
        with pytest.raises(ValueError, match="non-finite"):
            sep.separate(np.full((128, 2), value))
    source = tmp_path / "invalid.wav"
    out = tmp_path / "out"
    for channels, rate in [(1, 44100), (2, 48000)]:
        sf.write(source, np.zeros((99, channels)), rate)
        with pytest.raises(ValueError):
            sep.separate_file(source, out)
        assert not out.exists()
    sf.write(source, np.full((128, 2), np.nan), 44100, subtype="FLOAT")
    with pytest.raises(ValueError, match="non-finite"):
        sep.separate_file(source, out)
    assert not list(out.iterdir())


def test_cli_and_files(fixtures, tmp_path):
    model = fixtures / "long-small"
    source = tmp_path / "input.wav"
    audio = np.random.default_rng(8).normal(0, 0.1, (32769, 2)).astype(np.float32)
    sf.write(source, audio, 44100, subtype="FLOAT")
    output = tmp_path / "out"
    cmd = [
        "audivane-stems",
        source,
        "--model",
        model,
        "--output",
        output,
        "--stems",
        "4",
    ]
    subprocess.run(cmd, check=True)
    for name, expected in Separator(model, stems=4).separate(audio).items():
        path = output / f"{name}.wav"
        assert sf.info(path).subtype == "FLOAT"
        track, rate = sf.read(path)
        assert rate == 44100
        np.testing.assert_array_equal(track, expected)
    (output / "drums.wav").unlink()
    bass = (output / "bass.wav").read_bytes()
    with pytest.raises(FileExistsError):
        separate_file(source, output, model=model)
    assert not (output / "drums.wav").exists()
    assert (output / "bass.wav").read_bytes() == bass
    paths = separate_file(source, tmp_path / "all", model=model)
    assert tuple(paths) == SIX
    assert all(path.is_file() for path in paths.values())


def test_large_wave_format(tmp_path):
    from audivane_stems import _wav_format

    boundary = (2**32 - 4096) // 8
    assert _wav_format(boundary - 1) == "WAV"
    assert _wav_format(boundary) == "RF64"
    assert _wav_format(2**29 + 128) == "RF64"
    path = tmp_path / "long.wav"
    sf.write(path, np.zeros((5, 2)), 44100, subtype="FLOAT", format=_wav_format(boundary))
    assert sf.info(path).format == "RF64"
    assert sf.info(path).frames == 5
