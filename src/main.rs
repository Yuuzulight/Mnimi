use mnimi::Compression;
use std::env;
use std::ffi::OsString;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use tempfile::NamedTempFile;

const HELP: &str = "\
Mnimi 0.1.0
Usage:
  mnimi compress <input.wav> [-o <archive.mnimi>] [--adaptive | --store]
  mnimi decompress <archive.mnimi> [-o <output.wav>]
  mnimi verify <archive.mnimi>
  mnimi inspect <archive.mnimi>

Use --store to archive arbitrary files verbatim. For raw files, specify an
explicit restore path to recover the original extension. Outputs must be new.";

fn usage_error(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn staged(output: &Path) -> io::Result<NamedTempFile> {
    if output.symlink_metadata().is_ok() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "output already exists",
        ));
    }
    let parent = output.parent().filter(|path| !path.as_os_str().is_empty());
    tempfile::Builder::new()
        .prefix(".mnimi-")
        .suffix(".tmp")
        .tempfile_in(parent.unwrap_or_else(|| Path::new(".")))
}

fn open_input(path: &Path) -> io::Result<File> {
    if !path.metadata()?.is_file() {
        return Err(usage_error("input must be a regular file"));
    }
    File::open(path)
}

fn compress(path: &Path, output: &Path, compression: Compression) -> io::Result<()> {
    let file = open_input(path)?;
    let original = file.metadata()?;
    let mut input = BufReader::new(file);
    let mut temp = staged(output)?;
    let digest = {
        let mut buffer = BufWriter::new(temp.as_file_mut());
        let digest = mnimi::encode_with(&mut input, &mut buffer, compression)?;
        buffer.flush()?;
        digest
    };
    let info = mnimi::decode(&mut BufReader::new(temp.reopen()?), &mut io::sink())?;
    let current = input.get_ref().metadata()?;
    if info.sha256 != digest
        || info.original_bytes != original.len()
        || current.len() != original.len()
        || current.modified()? != original.modified()?
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "archive verification failed or source changed",
        ));
    }
    let archive_bytes = temp.as_file().metadata()?.len();
    temp.as_file().sync_all()?;
    temp.persist_noclobber(output)?;
    println!(
        "Verified {} ({} -> {} bytes)",
        output.display(),
        info.original_bytes,
        archive_bytes
    );
    Ok(())
}

fn restore(path: &Path, output: &Path) -> io::Result<()> {
    let mut input = BufReader::new(open_input(path)?);
    let mut temp = staged(output)?;
    {
        let mut buffer = BufWriter::new(temp.as_file_mut());
        mnimi::decode(&mut input, &mut buffer)?;
        buffer.flush()?;
    }
    temp.as_file().sync_all()?;
    temp.persist_noclobber(output)?;
    println!("Restored and verified {}", output.display());
    Ok(())
}

fn run(command: &str, mut args: impl Iterator<Item = OsString>) -> io::Result<()> {
    if !matches!(command, "compress" | "decompress" | "verify" | "inspect") {
        return Err(usage_error("unknown command"));
    }
    let path = PathBuf::from(
        args.next()
            .ok_or_else(|| usage_error("missing input path"))?,
    );
    let mut output = None;
    let mut compression = Compression::Fixed;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-o" | "--output")
                if output.is_none() && matches!(command, "compress" | "decompress") =>
            {
                output = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| usage_error("missing output path"))?,
                ));
            }
            Some("--store") if command == "compress" && compression == Compression::Fixed => {
                compression = Compression::Store;
            }
            Some("--adaptive") if command == "compress" && compression == Compression::Fixed => {
                compression = Compression::Adaptive;
            }
            _ => return Err(usage_error("unexpected option")),
        }
    }
    match command {
        "compress" => compress(
            &path,
            &output.unwrap_or_else(|| path.with_extension("mnimi")),
            compression,
        ),
        "decompress" => restore(&path, &output.unwrap_or_else(|| path.with_extension("wav"))),
        "verify" | "inspect" => {
            let file = open_input(&path)?;
            let archive_bytes = file.metadata()?.len();
            let info = mnimi::decode(&mut BufReader::new(file), &mut io::sink())?;
            println!("Verified {}", path.display());
            if command == "inspect" {
                let hash: String = info
                    .sha256
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect();
                println!(
                    "Original bytes: {}\nArchive bytes: {archive_bytes}\nSHA-256: {hash}",
                    info.original_bytes
                );
                println!(
                    "Raw blocks: {}\nRice blocks: {}",
                    info.raw_blocks, info.rice_blocks
                );
            }
            Ok(())
        }
        _ => unreachable!(),
    }
}

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    let Some(command) = args.next() else {
        println!("{HELP}");
        return ExitCode::SUCCESS;
    };
    match command.to_str() {
        Some("-h" | "--help") => println!("{HELP}"),
        Some("-V" | "--version") => println!("mnimi {}", env!("CARGO_PKG_VERSION")),
        Some(command) => {
            if let Err(error) = run(command, args) {
                eprintln!("mnimi: {error}");
                return if error.kind() == io::ErrorKind::InvalidInput {
                    ExitCode::from(2)
                } else {
                    ExitCode::FAILURE
                };
            }
        }
        None => {
            eprintln!("mnimi: invalid command");
            return ExitCode::from(2);
        }
    }
    ExitCode::SUCCESS
}
