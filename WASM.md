# Mnimi in WebAssembly

Build and test from the repository root with a local PCM WAV.

```sh
rustup target add wasm32-unknown-unknown
cargo build --locked --target wasm32-unknown-unknown --release --lib -j 2
node tests/wasm.mjs input.wav
```

Serve `target/wasm32-unknown-unknown/release/mnimi.wasm` as
`application/wasm`. No imports or generated glue are required.
For large inputs, run the synchronous codec in a Web Worker.

```js
const { instance } = await WebAssembly.instantiateStreaming(fetch('/mnimi.wasm'), {});
const api = instance.exports;

function convert(bytes, restore = false) {
    // bytes is a Uint8Array outside the module's memory.
    const ptr = api.alloc(bytes.byteLength);
    if (!ptr) throw new RangeError('Cannot allocate input');
    try {
        new Uint8Array(api.memory.buffer, ptr, bytes.byteLength).set(bytes);
        const out = restore ? api.decompress() : api.compress();
        if (!out) throw new Error('Invalid input or output limit exceeded');
        return new Uint8Array(api.memory.buffer, out, api.buffer_len()).slice();
    } finally {
        api.dealloc();
    }
}
```

Each instance owns one buffer. All lengths and pointers are byte counts
and offsets (wasm32 i32). Calling alloc, compress, decompress or dealloc
invalidates the previous pointer. Refresh memory views after calls that can
grow memory. A null return signals failure and clears the buffer.
A successful empty restore has a nonzero pointer and zero length.

Input and declared restore size are each limited to 512 MiB (536,870,912 bytes).
Website policy calls for a separate 500 MB ceiling and a warning above 250 MB.
Compression
uses the fixed predictor (version 1) and may produce a larger archive than
the input. Allow room for both buffers and codec scratch space. Memory
exhaustion can trap. For large recordings use the native streaming API.
