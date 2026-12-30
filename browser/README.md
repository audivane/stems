# Audivane Stems in a browser

This WebAssembly module runs the same Rust separator as the Python package.
It processes 44.1 kHz stereo audio on one thread with SIMD128. A Web Worker
can run it without WASI, shared memory, Python or a network connection once
the module and model are available.

## Build and test

Use a recent stable Rust toolchain, Bash and Node.js. Run these commands
in this directory with a local Small model folder.

```sh
rustup target add wasm32-unknown-unknown
./build.sh "$PWD/target/stems.wasm"
node check.mjs target/stems.wasm /path/to/small
```

The check loads the compiled module, tests invalid input and compares
single-hop and batched output after resetting. Optionally pass a third
argument naming a reference directory containing `input.f32` and
`expected.f32`. These are little-endian float32 arrays in the layouts
below, with the original delay intact. The check requires at least 90 dB
signal-to-error ratio for each stem.

## Worker interface

Instantiate the module with an empty imports object. Each instance owns one
stream. The module exports `memory` and the functions below. Pointers are
byte offsets into `memory.buffer`. Refresh typed array views after calls
that may grow memory. Read output only after a successful call.

1. Call `reserve(modelBytes, weightsBytes)` with the byte lengths of
   `model.json` and `weights.bin`. This clears the previous stream.
   Limits are 64 KiB and 36 MiB. A return value of 1 indicates success.
2. Copy those files into `Uint8Array` views starting at `model_ptr()` and
   `weights_ptr()`. Call `load()` once. It consumes both buffers, checks
   the weights against the model checksum and returns 1 on success.
   After a failure, start again with `reserve`.
3. Write 1 to 32 complete hops to a `Float32Array` at `input_ptr()`.
   Each hop contains 128 left samples followed by 128 right samples.
   Call `process(hops)`. It returns 1 on success and 0 on error.
4. Read `hops * 6 * 2 * 128` floats at `output_ptr()`. The dimensions are
   hop, stem, channel, sample. Stem order is drums, bass, vocals, guitar,
   piano, other. Read the result before processing the next batch.
5. Call `reset()` to clear history and audio buffers before a new track.
   The loaded model remains available.

For aligned offline output, append `alignment()` silent frames to the
input, then pad to a complete hop. Drop the first `alignment()` frames of
each stem and keep exactly the original number of frames. Small has a
128-frame delay.
