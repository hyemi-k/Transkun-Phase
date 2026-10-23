"""Download MAESTRO v2 and copy the six 2018 chamber-trio recordings.

48 kHz chamber wavs are resampled to 44.1 kHz on copy. MIDI files are copied as-is.

Source: https://magenta.withgoogle.com/datasets/maestro#v200
License: CC BY-NC-SA 4.0. The zip is not shipped in this repo.

Examples:
  python -m transkun.download_maestrov2Trio
  python -m transkun.download_maestrov2Trio --force
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

from .download_data import (
    TARGET_SR,
    convert_to_wav_44100_stereo,
    download_with_resume,
    extract_zip,
    probe_wav,
    repo_root,
    require_ffmpeg,
)

MAESTRO_V2_URL = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v2.0.0/maestro-v2.0.0.zip"
)

CHAMBER_STEMS = (
    "MIDI-Unprocessed_Chamber1_MID--AUDIO_07_R3_2018_wav--2",
    "MIDI-Unprocessed_Chamber2_MID--AUDIO_09_R3_2018_wav--3",
    "MIDI-Unprocessed_Chamber3_MID--AUDIO_10_R3_2018_wav--3",
    "MIDI-Unprocessed_Chamber4_MID--AUDIO_11_R3_2018_wav--3",
    "MIDI-Unprocessed_Chamber5_MID--AUDIO_18_R3_2018_wav--2",
    "MIDI-Unprocessed_Chamber6_MID--AUDIO_20_R3_2018_wav--3",
)


def find_maestro_v2_root(data_root: Path) -> Path | None:
    direct = data_root / "maestro-v2.0.0"
    if (direct / "maestro-v2.0.0.csv").is_file():
        return direct
    matches = list(data_root.rglob("maestro-v2.0.0.csv"))
    if matches:
        return matches[0].parent
    return None


def zip_top_folder(zip_path: Path) -> str | None:
    with zipfile.ZipFile(zip_path) as zf:
        tops = {Path(name).parts[0] for name in zf.namelist() if name and not name.startswith("__")}
    if len(tops) == 1:
        return next(iter(tops)).rstrip("/")
    return None


def extract_maestro_v2(zip_path: Path, data_root: Path) -> Path:
    data_root.mkdir(parents=True, exist_ok=True)
    top = zip_top_folder(zip_path)
    if top == "maestro-v2.0.0":
        extract_zip(zip_path, data_root)
        return data_root / "maestro-v2.0.0"
    dest = data_root / "maestro-v2.0.0"
    extract_zip(zip_path, dest)
    return dest


def collect_chamber_files(maestro_root: Path) -> list[Path]:
    files = [p for p in maestro_root.rglob("*") if p.is_file() and p.stem in CHAMBER_STEMS]
    files.sort()
    found = {p.stem for p in files}
    missing = [stem for stem in CHAMBER_STEMS if stem not in found]
    if missing:
        raise FileNotFoundError(
            "Missing chamber files in {}:\n  {}".format(maestro_root, "\n  ".join(missing))
        )
    return files


def chamber_dest_complete(dest: Path) -> bool:
    if not dest.is_dir():
        return False
    stems = {p.stem for p in dest.iterdir() if p.is_file()}
    if not all(stem in stems for stem in CHAMBER_STEMS):
        return False
    for wav in dest.glob("*.wav"):
        info = probe_wav(wav)
        if info is None or info["fs"] != TARGET_SR:
            return False
    return True


def copy_chamber_files(files: list[Path], dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    ffmpeg = require_ffmpeg()
    for src in files:
        dst = dest / src.name
        if src.suffix.lower() != ".wav":
            shutil.copy2(src, dst)
            print(f"Copied {src.name}")
            continue
        info = probe_wav(src)
        if info is None:
            raise RuntimeError(f"Unreadable wav: {src}")
        if info["fs"] == TARGET_SR:
            shutil.copy2(src, dst)
            print(f"Copied {src.name} ({TARGET_SR} Hz)")
            continue
        convert_to_wav_44100_stereo(ffmpeg, src, dst)
        print(f"Copied {src.name} ({info['fs']} Hz -> {TARGET_SR} Hz)")


def main(argv=None) -> int:
    root = repo_root()
    parser = argparse.ArgumentParser(
        description="Download MAESTRO v2 and copy the six chamber-trio recordings, resampling 48 kHz wavs to 44.1 kHz."
    )
    parser.add_argument("--data-root", default=str(root / "data"))
    parser.add_argument("--zip", default="", help="Destination zip path (default: data/maestro-v2.0.0.zip)")
    parser.add_argument(
        "--maestro-root",
        default="",
        help="Existing extracted MAESTRO v2 root (skip download)",
    )
    parser.add_argument(
        "--chamber-dir",
        default="",
        help="Folder for the six chamber files (default: data/maestrov2Trio)",
    )
    parser.add_argument("--force", action="store_true", help="Re-download / re-copy even if files exist")
    args = parser.parse_args(argv)

    data_root = Path(args.data_root)
    zip_path = Path(args.zip) if args.zip else data_root / "maestro-v2.0.0.zip"
    chamber_dir = Path(args.chamber_dir) if args.chamber_dir else data_root / "maestrov2Trio"

    if chamber_dest_complete(chamber_dir) and not args.force:
        print(f"Chamber files already found at {chamber_dir}")
        return 0

    if args.maestro_root:
        maestro_root = Path(args.maestro_root)
        if not maestro_root.is_dir():
            raise FileNotFoundError(f"MAESTRO v2 root not found: {maestro_root}")
    else:
        maestro_root = find_maestro_v2_root(data_root)
        if maestro_root is None or args.force:
            print(f"Downloading MAESTRO v2 from {MAESTRO_V2_URL}")
            print("Archive is about 103GB.")
            if not zip_path.is_file() or args.force:
                download_with_resume(MAESTRO_V2_URL, zip_path)
            else:
                print(f"Using existing zip: {zip_path}")
            maestro_root = extract_maestro_v2(zip_path, data_root)

    maestro_root = find_maestro_v2_root(maestro_root.parent) or maestro_root
    files = collect_chamber_files(maestro_root)
    copy_chamber_files(files, chamber_dir)
    print(f"Chamber files ready: {chamber_dir} ({len(files)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
