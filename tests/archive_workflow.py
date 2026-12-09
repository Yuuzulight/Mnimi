"""Local rclone integration test for the optional archive CLI."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rclone", default="rclone")
    parser.add_argument("--mnimi", default="mnimi")
    args = parser.parse_args()
    workflow = Path(__file__).resolve().parents[1] / "tools" / "mnimi_archive.py"

    with tempfile.TemporaryDirectory(prefix="mnimi-storage-test-") as work:
        root = Path(work)
        source_dir = root / "sources"
        source_dir.mkdir()
        nested = source_dir / "next day"
        nested.mkdir()
        storage = root / "storage"
        source = nested / "meeting.wav"
        for file in [source, source_dir / "other.wav"]:
            with wave.open(str(file), "wb") as output:
                output.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
                output.writeframes(b"\0\0" * 8192)
        original = source.read_bytes()

        command = [sys.executable, str(workflow), "--rclone", args.rclone,
                   "--mnimi", args.mnimi, "--storage", str(storage)]

        def invoke(*arguments, success=True):
            completed = subprocess.run([*command, *map(str, arguments)], capture_output=True, text=True)
            assert (completed.returncode == 0) == success, completed.stdout + completed.stderr
            return completed.stdout

        invoke("batch", source_dir, "--adaptive")
        files = sorted(path.name for path in storage.iterdir())
        assert len(files) == 4
        invoke("batch", source_dir, "--adaptive")
        invoke("batch-remote", source_dir, "--adaptive")
        assert sorted(path.name for path in storage.iterdir()) == files
        key = next(line.split("\t", 1)[0] for line in invoke("list").splitlines()
                   if line.endswith("\tnext day/meeting.wav"))
        output = root / "restored.wav"
        invoke("restore", key, "--output", output)
        assert output.read_bytes() == original == source.read_bytes()
        invoke("restore", key, "--output", source, success=False)
        assert source.read_bytes() == original

        archive = storage / (key + ".mnimi")
        corrupt = archive.read_bytes() + b"\0"
        archive.write_bytes(corrupt)
        rejected = root / "corrupt.wav"
        invoke("restore", key, "--output", rejected, success=False)
        assert not rejected.exists()
        invoke("batch", source_dir, "--adaptive", success=False)
        assert archive.read_bytes() == corrupt
    print("Passed recursive batch, immutable retry, listing, byte-exact restore, no overwrite and corruption rejection.")


if __name__ == "__main__":
    main()
