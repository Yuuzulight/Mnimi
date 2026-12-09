#!/usr/bin/env python3
"""Batch Mnimi archival through an optional rclone storage remote."""
import argparse
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile


HEX = re.compile(r"[0-9a-f]{64}")
RECEIPT_LIMIT = 16 * 1024


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def run(*arguments):
    return subprocess.run(arguments, check=True, stdout=subprocess.PIPE, encoding="utf-8").stdout


@dataclass(frozen=True)
class Storage:
    root: str
    rclone: str

    def object(self, name):
        if self.root.endswith(":") or self.root.endswith(("/", "\\")):
            return self.root + name
        return self.root + "/" + name

    def copy_up(self, path):
        destination = self.object(path.name)
        command = [self.rclone, "lsjson", "--stat", "--", destination]
        result = subprocess.run(command, capture_output=True, encoding="utf-8")
        if result.returncode == 0:
            if json.loads(result.stdout).get("IsDir"):
                raise ValueError(f"storage path is a directory: {path.name}")
            # The caller downloads and verifies existing objects as well as new ones.
            return
        if result.returncode not in (3, 4):
            raise ValueError(f"cannot check destination for {path.name}: {result.stderr.strip()}")
        run(self.rclone, "copyto", "--ignore-existing", "--immutable", "--checksum",
            "--", str(path), destination)

    def copy_down(self, name, path, *, max_size=None):
        flags = ["--count", str(max_size + 1)] if max_size is not None else []
        with path.open("xb") as output:
            subprocess.run([self.rclone, "cat", *flags, "--", self.object(name)],
                           check=True, stdout=output)
        if max_size is not None and path.stat().st_size > max_size:
            raise ValueError(f"storage returned too many bytes for {name}")

    def ids(self):
        listing = run(self.rclone, "lsf", "--files-only", "--include", "*.json", "--", self.root)
        return sorted({line[:-5] for line in listing.splitlines() if line.endswith(".json") and HEX.fullmatch(line[:-5])})

    def recordings(self):
        listing = json.loads(run(self.rclone, "lsjson", "--recursive", "--files-only",
                                 "--ignore-case", "--include", "*.wav", "--", self.root))
        files = {}
        for entry in listing:
            name, size = entry["Path"], entry["Size"]
            path = PurePosixPath(name)
            if (path.is_absolute() or ".." in path.parts or "\\" in name
                    or path.suffix.lower() != ".wav" or type(size) is not int or size <= 0):
                raise ValueError(f"invalid source recording in storage: {name!r}")
            if name in files:
                raise ValueError(f"duplicate source recording path in storage: {name!r}")
            files[name] = size
        return sorted(files.items())


def key_for(relative_path, archive_hash):
    return sha256(relative_path.encode("utf-8", errors="surrogatepass") + b"\0" + bytes.fromhex(archive_hash)).hexdigest()


def check_file(path, length, expected):
    if path.stat().st_size != length or digest(path) != expected:
        raise ValueError(f"integrity check failed for {path.name}")


def publish(storage, source, relative_path, mnimi, workspace, adaptive):
    archive = workspace / "encoded.mnimi"
    restored = workspace / "verify-source.wav"
    source_length = source.stat().st_size
    original_hash = digest(source)
    options = ["--adaptive"] if adaptive else []
    run(mnimi, "compress", str(source), "-o", str(archive), *options)
    run(mnimi, "decompress", str(archive), "-o", str(restored))
    check_file(restored, source_length, original_hash)
    check_file(source, source_length, original_hash)

    archive_hash = digest(archive)
    key = key_for(relative_path, archive_hash)
    payload = workspace / (key + ".mnimi")
    archive.rename(payload)
    archive_bytes = payload.stat().st_size
    receipt = workspace / (key + ".json")
    entry = {
        "version": 1, "id": key, "source": relative_path,
        "source_bytes": source_length, "source_sha256": original_hash,
        "archive_bytes": archive_bytes, "archive_sha256": archive_hash,
    }
    content = (json.dumps(entry, ensure_ascii=True, sort_keys=True, indent=2) + "\n").encode("ascii")
    if len(content) > RECEIPT_LIMIT:
        raise ValueError("archive receipt is too large")
    receipt.write_bytes(content)

    storage.copy_up(payload)
    uploaded = workspace / "verify-upload.mnimi"
    storage.copy_down(payload.name, uploaded, max_size=archive_bytes)
    check_file(uploaded, archive_bytes, archive_hash)
    storage.copy_up(receipt)
    uploaded_receipt = workspace / "verify-receipt.json"
    storage.copy_down(receipt.name, uploaded_receipt, max_size=RECEIPT_LIMIT)
    if uploaded_receipt.read_bytes() != content:
        raise ValueError("uploaded receipt does not match")
    return entry


def local_recordings(directory):
    if not directory.is_dir():
        raise ValueError("batch input must be a directory")
    for base, dirs, names in os.walk(directory, followlinks=False, onerror=fail_walk):
        folder = Path(base)
        dirs[:] = sorted(name for name in dirs if not (folder / name).is_symlink()
                         and not getattr(folder / name, "is_junction", lambda: False)())
        for name in sorted(names):
            path = folder / name
            if path.suffix.lower() != ".wav" or path.is_symlink() or not path.is_file():
                continue
            yield path.relative_to(directory).as_posix(), path


def batch(storage, recordings, mnimi, adaptive, source_storage=None):
    completed = failed = 0
    for relative_path, source in recordings:
        try:
            with tempfile.TemporaryDirectory(prefix="mnimi-archive-") as directory:
                workspace = Path(directory)
                if source_storage is not None:
                    size = source
                    source = workspace / "source.wav"
                    source_storage.copy_down(relative_path, source, max_size=size)
                    if source.stat().st_size != size:
                        raise ValueError("source recording size changed during download")
                entry = publish(storage, source, relative_path, mnimi, workspace, adaptive)
            print(f"{entry['source']}: {entry['source_bytes']} -> {entry['archive_bytes']} bytes | {entry['id']}", flush=True)
            completed += 1
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f"{relative_path}: {error}", file=sys.stderr)
            failed += 1
    print(f"{completed} archives verified in storage; {failed} failed")
    return 1 if failed or not completed else 0


def fail_walk(error):
    raise error


def load_receipt(path, key):
    if path.stat().st_size > RECEIPT_LIMIT:
        raise ValueError("archive receipt is too large")
    entry = json.loads(path.read_bytes())
    if (
        not isinstance(entry, dict)
        or entry.get("id") != key
        or type(entry.get("version")) is not int
        or entry["version"] != 1
        or not isinstance(entry.get("source"), str)
        or any(type(entry.get(field)) is not int or not 0 < entry[field] < 2**64
               for field in ("source_bytes", "archive_bytes"))
        or any(not isinstance(entry.get(field), str) or not HEX.fullmatch(entry[field])
               for field in ("source_sha256", "archive_sha256"))
        or key_for(entry["source"], entry["archive_sha256"]) != key
    ):
        raise ValueError("invalid archive receipt")
    return entry


def restore(storage, key, output, mnimi):
    if not HEX.fullmatch(key):
        raise ValueError("archive ID must be a 64-character lowercase SHA-256")
    if os.path.lexists(output):
        raise FileExistsError(f"output already exists: {output}")
    with tempfile.TemporaryDirectory(prefix=".mnimi-restore-", dir=output.parent) as work:
        workspace = Path(work)
        receipt = workspace / "receipt.json"
        storage.copy_down(key + ".json", receipt, max_size=RECEIPT_LIMIT)
        entry = load_receipt(receipt, key)
        payload = workspace / "input.mnimi"
        storage.copy_down(key + ".mnimi", payload, max_size=entry["archive_bytes"])
        check_file(payload, entry["archive_bytes"], entry["archive_sha256"])
        candidate = workspace / "output.wav"
        run(mnimi, "decompress", str(payload), "-o", str(candidate))
        check_file(candidate, entry["source_bytes"], entry["source_sha256"])
        if os.name == "nt":
            candidate.rename(output)
        else:
            os.link(candidate, output)
    print(f"Restored and verified {output} | {entry['source_sha256']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", required=True, help="rclone remote path, such as gdrive:Mnimi, or an absolute local path")
    parser.add_argument("--mnimi", default="mnimi", help="Path to the Mnimi executable")
    parser.add_argument("--rclone", default="rclone", help="Path to the rclone executable")
    commands = parser.add_subparsers(dest="command", required=True)
    batch_parser = commands.add_parser("batch", help="Archive every WAV in a folder tree")
    batch_parser.add_argument("directory", type=Path)
    batch_parser.add_argument("--adaptive", action="store_true", help="Try smaller PCM blocks")
    remote_parser = commands.add_parser("batch-remote", help="Read finalized WAVs from another storage folder")
    remote_parser.add_argument("source", help="rclone source folder, such as drive:Meetings/2026-12-09")
    remote_parser.add_argument("--adaptive", action="store_true", help="Try smaller PCM blocks")
    commands.add_parser("list", help="List archive IDs and original relative paths")
    restore_parser = commands.add_parser("restore", help="Download, verify and restore one original WAV")
    restore_parser.add_argument("id")
    restore_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    storage = Storage(args.storage, args.rclone)
    if not args.storage or not (Path(args.storage).is_absolute() or ":" in args.storage):
        parser.error("--storage needs an absolute local path or a configured rclone remote")
    try:
        if args.command == "batch":
            return batch(storage, local_recordings(args.directory.resolve()), args.mnimi, args.adaptive)
        if args.command == "batch-remote":
            source = Storage(args.source, args.rclone)
            return batch(storage, source.recordings(), args.mnimi, args.adaptive, source)
        if args.command == "list":
            with tempfile.TemporaryDirectory(prefix="mnimi-list-") as work:
                for key in storage.ids():
                    path = Path(work) / (key + ".json")
                    storage.copy_down(path.name, path, max_size=RECEIPT_LIMIT)
                    print(f"{key}\t{load_receipt(path, key)['source']}")
        if args.command == "restore":
            restore(storage, args.id, args.output.absolute(), args.mnimi)
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"mnimi archive: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
