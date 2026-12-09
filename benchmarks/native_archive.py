"""Compare byte-exact WAV archives with native codec CLIs."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter


def hash_file(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def timed(args):
    start = perf_counter()
    subprocess.run([str(arg) for arg in args], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.PIPE)
    return round(perf_counter() - start, 6)


def compare(args, source, workspace):
    original_hash = hash_file(source)
    original_size = source.stat().st_size
    cases = [
        ("mnimi-fixed", "mnimi", [args.mnimi, "compress"], [args.mnimi, "decompress"], []),
        ("mnimi-adaptive", "mnimi", [args.mnimi, "compress"], [args.mnimi, "decompress"], ["--adaptive"]),
        ("flac-5", "flac", [args.flac, "-sV", "-5", "--keep-foreign-metadata-if-present"],
         [args.flac, "-sd", "--keep-foreign-metadata-if-present"], []),
        ("flac-8", "flac", [args.flac, "-sV", "-8", "--keep-foreign-metadata-if-present"],
         [args.flac, "-sd", "--keep-foreign-metadata-if-present"], []),
        ("wavpack", "wv", [args.wavpack, "-qm"], [args.wvunpack, "-q"], []),
        ("wavpack-high", "wv", [args.wavpack, "-qhm"], [args.wvunpack, "-q"], []),
    ]
    rows = []
    for name, extension, encoder, decoder, options in cases:
        archive = workspace / f"{name}.{extension}"
        restored = workspace / f"{name}.wav"
        row = {"fixture": source.name, "codec": name, "source_bytes": original_size}
        try:
            enc_time = timed([*encoder, source, "-o", archive, *options])
            dec_time = timed([*decoder, archive, "-o", restored])
            archived_size = archive.stat().st_size
            row.update(archive_bytes=archived_size, saved_percent=round(100 * (1 - archived_size / original_size), 3),
                       encode_seconds=enc_time, decode_seconds=dec_time,
                       whole_file_sha256_match=hash_file(restored) == original_hash)
        except (OSError, subprocess.CalledProcessError) as error:
            row["error"] = str(error)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for binary in ("mnimi", "flac", "wavpack", "wvunpack"):
        parser.add_argument("--" + binary, default=binary)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("wav", nargs="+", type=Path)
    args = parser.parse_args()
    rows = []
    for source in args.wav:
        with tempfile.TemporaryDirectory(prefix="mnimi-native-") as directory:
            rows.extend(compare(args, source, Path(directory)))
    with args.output.open("x", encoding="utf-8") as report:
        json.dump(rows, report, indent=2)
        report.write("\n")
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
