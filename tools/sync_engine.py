"""Refresh or verify the vendored sources against a local DSP checkout."""

import argparse
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "src"
MODULES = (
    "native/kernels.rs",
    "native/x86.rs",
    "native/wasm.rs",
    "tensor/mod.rs",
    "tensor/context.rs",
    "tensor/joint.rs",
    "tensor/joint/attention.rs",
    "tensor/joint/lookahead.rs",
    "tensor/joint/recurrent.rs",
    "tensor/memory.rs",
    "tensor/spectral.rs",
    "tensor/timeline.rs",
    "tensor/trunk.rs",
    "tensor/weights.rs",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dsp", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = args.dsp / "crates/stems/src"
    files = {name: (source / name).read_bytes() for name in MODULES}
    for name, data in files.items():
        dest = DEST / name
        if args.check:
            if not dest.is_file() or dest.read_bytes() != data:
                parser.error(f"engine source differs: {name}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)


if __name__ == "__main__":
    main()
