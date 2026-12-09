"""Offline benchmark for the release CLI and optional FFmpeg competitors."""
import argparse
from array import array
import ctypes
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
import wave


RATE = 16_000
ROOT = Path(__file__).resolve().parents[1]


if os.name == "nt":
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("page_faults", wintypes.DWORD),
            ("peak_working_set", ctypes.c_size_t),
            ("other_counters", ctypes.c_size_t * 7),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    memory_info = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    memory_info.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD
    ]
    memory_info.restype = wintypes.BOOL


def run(arguments, measure=False):
    arguments = [str(arg) for arg in arguments]
    if not measure:
        subprocess.run(arguments, check=True, stdout=subprocess.DEVNULL)
        return
    start = time.perf_counter()
    with subprocess.Popen(arguments, stdout=subprocess.DEVNULL) as child:
        peak = None
        if os.name == "nt":
            handle = kernel.OpenProcess(0x0410, False, child.pid)
            if handle:
                try:
                    counters = ProcessMemoryCounters()
                    counters.cb = ctypes.sizeof(counters)
                    while True:
                        if memory_info(handle, ctypes.byref(counters), counters.cb):
                            peak = max(peak or 0, counters.peak_working_set)
                        if child.poll() is not None:
                            break
                        time.sleep(0.005)
                finally:
                    kernel.CloseHandle(handle)
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, arguments)
    return round(time.perf_counter() - start, 6), peak


def checksum(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def synthetic(path, seconds, noisy=False):
    rng = random.Random(483)
    if noisy:
        motif = rng.randbytes(RATE * 2)
    else:
        samples = array("h")
        phase = 0.0
        for i in range(RATE * 4):
            t = i / RATE
            phase += math.tau * (130 + 50 * math.sin(math.tau * 0.8 * t)) / RATE
            gain = abs(math.sin(math.tau * 2 * t)) if t % 2 < 1.6 else 0
            tone = 0.7 * math.sin(phase) + 0.3 * math.sin(3 * phase)
            samples.append(round(10_000 * gain * tone) + rng.randrange(-35, 36))
        if sys.byteorder == "big":
            samples.byteswap()
        motif = samples.tobytes()
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        for _ in range(seconds * RATE * 2 // len(motif)):
            output.writeframesraw(motif)


def ffmpeg_prefix(ffmpeg):
    return [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1", "-y"]


def bench_file(source, directory, executable, ffmpeg):
    source_bytes = source.stat().st_size
    original_hash = checksum(source)
    rows = []
    mnimi_archive = directory / "archive.mnimi"
    restored = directory / "restored.wav"
    encode_stats = run([executable, "compress", source, "-o", mnimi_archive], True)
    decode_stats = run([executable, "decompress", mnimi_archive, "-o", restored], True)
    if checksum(restored) != original_hash:
        raise RuntimeError(f"whole-file checksum differs for {source.name}")

    def record(codec, archive, encoded, decoded, exact_restore):
        size = archive.stat().st_size
        rows.append({
            "file": source.name, "input_sha256": original_hash, "codec": codec,
            "source_bytes": source_bytes, "archive_bytes": size,
            "saved_percent": round(100 * (1 - size / source_bytes), 3),
            "encode_seconds": encoded[0], "decode_seconds": decoded[0],
            "encode_peak_working_set_bytes": encoded[1],
            "decode_peak_working_set_bytes": decoded[1],
            "whole_file_sha256_match": exact_restore, "pcm_match": True,
        })

    record("mnimi", mnimi_archive, encode_stats, decode_stats, True)
    if ffmpeg:
        prefix = ffmpeg_prefix(ffmpeg)
        pcm = directory / "source.pcm"
        out_pcm = directory / "restored.pcm"
        run(prefix + ["-i", source, "-map", "0:a:0", "-f", "s32le", pcm])
        pcm_hash = checksum(pcm)
        for codec, extension, options in [
            ("flac", "flac", ["-compression_level", "5"]),
            ("wavpack", "wv", []),
        ]:
            archive = directory / ("archive." + extension)
            encoded = run(prefix + ["-i", source, "-map", "0:a:0", "-c:a", codec,
                                    "-threads", "1", *options, archive], True)
            decoded = run(prefix + ["-i", archive, "-map", "0:a:0", "-c:a", "pcm_s32le",
                                    "-threads", "1", "-f", "s32le", out_pcm], True)
            if checksum(out_pcm) != pcm_hash:
                raise RuntimeError(f"{codec} PCM checksum differs for {source.name}")
            record("ffmpeg-" + codec, archive, encoded, decoded, None)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    suffix = ".exe" if os.name == "nt" else ""
    parser.add_argument("--mnimi", type=Path, default=ROOT / "target" / "release" / ("mnimi" + suffix))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wav", type=Path, action="append", default=[])
    parser.add_argument("--mnimi-only", action="store_true")
    parser.add_argument("--skip-synthetic", action="store_true")
    args = parser.parse_args()
    inputs = list(args.wav)
    ffmpeg = None if args.mnimi_only else shutil.which("ffmpeg")
    if not args.mnimi_only and not ffmpeg:
        parser.error("FFmpeg is unavailable. Pass --mnimi-only to run without it.")
    if not inputs and args.skip_synthetic:
        parser.error("provide one or more --wav inputs when skipping synthetic fixtures")

    rows = []
    with tempfile.TemporaryDirectory(prefix="mnimi-bench-") as temporary:
        root = Path(temporary)
        if not args.skip_synthetic:
            for label, seconds, noisy in [("voiced-60s", 60, False),
                                           ("voiced-1h", 3600, False),
                                           ("noise-30s", 30, True)]:
                path = root / (label + ".wav")
                synthetic(path, seconds, noisy)
                inputs.append(path)
        for source in inputs:
            with tempfile.TemporaryDirectory(dir=root) as directory:
                rows.extend(bench_file(source, Path(directory), args.mnimi.resolve(), ffmpeg))

    def version(*command):
        return subprocess.check_output(command, text=True).splitlines()[0]
    report = {
        "platform": platform.platform(), "cpu": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
        "python": platform.python_version(), "mnimi": version(args.mnimi, "--version"),
        "ffmpeg": version(ffmpeg, "-version") if ffmpeg else None,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Use a new result path so a run cannot overwrite an earlier report.
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
