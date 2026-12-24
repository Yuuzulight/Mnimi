// node tests/wasm.mjs path/to/input.wav [path/to/mnimi.wasm]
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

const wav = readFileSync(process.argv[2]);
const bytes = readFileSync(process.argv[3] ?? 'target/wasm32-unknown-unknown/release/mnimi.wasm');
const { module, instance } = await WebAssembly.instantiate(bytes, {});
assert.deepEqual(WebAssembly.Module.imports(module), []);
const api = instance.exports;

function run(input, operation) {
    const ptr = api.alloc(input.length);
    assert(ptr);
    new Uint8Array(api.memory.buffer, ptr, input.length).set(input);
    const result = operation();
    if (!result) {
        assert.equal(api.buffer_len(), 0);
        return null;
    }
    // Rust may grow memory during the operation. Copy before releasing.
    const copy = new Uint8Array(api.memory.buffer, result, api.buffer_len()).slice();
    api.dealloc();
    return copy;
}

assert.equal(api.alloc(512 * 1024 * 1024 + 1), 0);
assert.equal(api.alloc(0xffffffff), 0);
assert.equal(run(Buffer.from('bad'), api.compress), null);
const archive = run(wav, api.compress);
assert(archive);
const restored = run(archive, api.decompress);
assert(restored);
const hash = data => createHash('sha256').update(data).digest('hex');
assert.equal(hash(restored), hash(wav));
assert(wav.equals(restored));
console.log({ input: wav.length, archive: archive.length, sha256: hash(restored) });
archive[archive.length - 1] ^= 1;
assert.equal(run(archive, api.decompress), null);
archive.fill(255, 8, 16);
assert.equal(run(archive, api.decompress), null);
