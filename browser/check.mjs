// Exercise the compiled module, including its real memory interface.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const [, , wasm, small, reference] = process.argv;
if (!wasm || !small) throw new Error('usage: node check.mjs <module.wasm> <small> [reference-dir]');
const { instance, module } = await WebAssembly.instantiate(readFileSync(wasm), {});
assert.deepEqual(WebAssembly.Module.imports(module), []);
const api = instance.exports;
const model = readFileSync(join(small, 'model.json'));
const weights = readFileSync(join(small, 'weights.bin'));
const stereo = 2 * 128;
const six = 6 * stereo;
const input = () => new Float32Array(api.memory.buffer, api.input_ptr(), 32 * stereo);
const output = () => new Float32Array(api.memory.buffer, api.output_ptr(), 32 * six);

function stage() {
  assert.equal(api.reserve(model.length, weights.length), 1);
  assert.ok(api.model_ptr() && api.weights_ptr());
  new Uint8Array(api.memory.buffer, api.model_ptr(), model.length).set(model);
  new Uint8Array(api.memory.buffer, api.weights_ptr(), weights.length).set(weights);
}

assert.equal(api.load(), 0);
for (const lengths of [[0, 8], [32, 0], [65537, 4], [32, (36 << 20) + 1], [-1, -1]]) {
  assert.equal(api.reserve(...lengths), 0);
}
stage();
new Uint8Array(api.memory.buffer, api.weights_ptr(), 1)[0] ^= 1;
assert.equal(api.load(), 0);
assert.equal(api.process(1), 0);
assert.equal(api.input_ptr(), 0);
assert.equal(api.output_ptr(), 0);
assert.equal(api.alignment(), 0);

stage();
assert.equal(api.load(), 1);
assert.equal(api.model_ptr(), 0);
assert.equal(api.weights_ptr(), 0);
assert.equal(api.alignment(), 128);
for (const n of [-1, 0, 33]) assert.equal(api.process(n), 0);

// An invalid late sample must reject the whole call before any state advances.
const signal = Float32Array.from({ length: 32 * stereo }, (_, i) => 0.1 * Math.sin(i * 0.2));
input().set(signal);
input()[signal.length - 1] = NaN;
assert.equal(api.process(32), 0);
input().set(signal);
assert.equal(api.process(32), 1);
const first = output().slice();
assert.ok(first.every(Number.isFinite) && first.some(x => x !== 0));
api.reset();
for (let i = 0; i < 32; i++) {
  input().set(signal.subarray(i * stereo, (i + 1) * stereo));
  assert.equal(api.process(1), 1);
  assert.deepEqual(output().subarray(0, six), first.subarray(i * six, (i + 1) * six));
}
console.log('Passed bounds, checksum, non-finite input, reset and batching checks.');

if (reference) {
  const floats = name => {
    const data = readFileSync(join(reference, name));
    assert.equal(data.length % 4, 0);
    return new Float32Array(data.buffer, data.byteOffset, data.length / 4);
  };
  const samples = floats('input.f32');
  const expected = floats('expected.f32');
  const hops = samples.length / stereo;
  assert.ok(Number.isInteger(hops) && hops > 0);
  assert.equal(expected.length, hops * six);
  const signalPower = Array(6).fill(0);
  const errorPower = Array(6).fill(0);
  api.reset();
  for (let start = 0, n = 1; start < hops; n = n % 32 + 1) {
    const batch = Math.min(n, hops - start);
    input().set(samples.subarray(start * stereo, (start + batch) * stereo));
    assert.equal(api.process(batch), 1);
    const actual = output();
    for (let j = 0; j < batch * six; j++) {
      const stem = Math.floor(j / stereo) % 6;
      const want = expected[start * six + j];
      signalPower[stem] += want ** 2;
      errorPower[stem] += (actual[j] - want) ** 2;
    }
    start += batch;
  }
  const names = ['drums', 'bass', 'vocals', 'guitar', 'piano', 'other'];
  for (const [i, name] of names.entries()) {
    const snr = 10 * Math.log10(signalPower[i] / Math.max(1e-30, errorPower[i]));
    console.log(name, snr.toFixed(2), 'dB SNR over', hops, 'hops');
    assert.ok(Number.isFinite(snr) && snr >= 90);
  }
}
