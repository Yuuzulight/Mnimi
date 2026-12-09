# Optional Google Drive archive

The archive tool is a Python 3.11+ companion to the offline codec. It requires [rclone](https://rclone.org/install/) and the built Mnimi executable. The tool never edits, moves, or deletes source recordings.

## Connect Google Drive

Run `rclone config`, create a Google Drive remote named `mnimi-drive`, and complete the browser consent screen. In the advanced settings, set `root_folder_id` to the dedicated Mnimi archive folder ID. The ID is the last segment of the folder URL. Choose an authorization scope with access to that folder and its contents. Access to a preexisting folder may require the Drive scope. The configured root controls where this remote operates. [Google Drive backend setup](https://rclone.org/drive/)

Keep rclone’s credentials in its normal local configuration. Keep the archive folder private if it contains private meetings. Start with finalized recordings and use a single batch writer per Drive folder because Google Drive permits duplicate names. The tool does not watch folders or schedule uploads.

## Archive and restore

Build the Rust executable with `cargo build --release --locked`. Put it on PATH or pass its location with `--mnimi`. Pass rclone’s location with `--rclone` if needed. These options go before the subcommand.

```text
python tools/mnimi_archive.py --storage mnimi-drive: batch "path/to/daily recordings"
python tools/mnimi_archive.py --storage mnimi-drive: list
python tools/mnimi_archive.py --storage mnimi-drive: restore ARCHIVE_ID --output restored.wav
```

When the original WAVs are already on Drive, set up a source remote with read access to the recordings folder. Pass a day folder as the input to download each WAV into private temporary storage, then archive it through the same verified workflow.

```text
python tools/mnimi_archive.py --storage mnimi-drive: batch-remote "meeting-source:2026/day folder"
```

An absolute local folder can be used as `--storage` to test the same commands without connecting to Drive. Append `--adaptive` to the batch command to opt into extra block search. Changing encoder modes can create a new archive ID for the same source, so use one mode consistently when rerunning a batch.

Run `python tests/archive_workflow.py --mnimi PATH_TO_MNIMI` to exercise the local rclone backend with temporary synthetic recordings.

Batch scans the input directory tree for WAVs. For each recording it compresses and restores a temporary archive, checks the source and restored file’s SHA-256, then uploads the payload. It downloads that payload and checks its SHA-256 before uploading a JSON receipt. The receipt records the original relative path, sizes, and hashes. Archive IDs bind the relative path to the archive SHA-256. An interrupted run can leave an unlisted archive with no receipt. Rerunning unchanged inputs with the same encoder and mode reuses matching objects, verifies them again, and finishes the receipt.

The restore command downloads both objects, checks archive size and SHA-256, runs the codec, and checks the restored file against the original size and SHA-256. It publishes to a new output path. Linux and macOS restore destinations need a filesystem supporting hard links for no-clobber publication.

`list` shows the IDs and original relative filenames of objects with valid receipts. An unsupported WAV or failed transfer causes a nonzero batch exit. Other recordings can complete in the same run. The checksum checks establish integrity against the published receipt. They do not sign or encrypt the recording.
