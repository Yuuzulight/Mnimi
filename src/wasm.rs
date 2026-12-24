//! Single buffer per instance. Host pointers never enter Rust.
use std::cell::RefCell;
use std::io;

pub(super) const LIMIT: usize = 128 * 1024 * 1024;
thread_local! {
    static BUFFER: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[unsafe(no_mangle)]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    dealloc();
    BUFFER.with_borrow_mut(|buf| {
        if len == 0 || len > LIMIT || buf.try_reserve_exact(len).is_err() {
            return std::ptr::null_mut();
        }
        buf.resize(len, 0);
        buf.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn dealloc() {
    BUFFER.set(Vec::new());
}

fn transform(codec: fn(&[u8]) -> io::Result<Vec<u8>>) -> *const u8 {
    let input = BUFFER.take();
    match codec(&input) {
        Ok(output) => {
            let ptr = output.as_ptr();
            BUFFER.set(output);
            ptr
        }
        Err(_) => std::ptr::null(),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn compress() -> *const u8 {
    transform(crate::compress_wav_bytes)
}

#[unsafe(no_mangle)]
pub extern "C" fn decompress() -> *const u8 {
    transform(crate::decompress_mnimi_bytes)
}

#[unsafe(no_mangle)]
pub extern "C" fn buffer_len() -> usize {
    BUFFER.with_borrow(Vec::len)
}
