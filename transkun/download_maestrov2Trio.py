"""Copy the MAESTRO v2 chamber-trio subset listed in maestro-v2.0.0-Trio.csv.

Pass --maestro-root to an already-extracted MAESTRO v2 folder. The script does
not download unless --download is set.

48 kHz chamber wavs are resampled to 44.1 kHz on copy. MIDI files are copied as-is.

Source: https://magenta.withgoogle.com/datasets/maestro#v200
License: CC BY-NC-SA 4.0. The zip is not shipped in this repo.

Examples:
  python -m transkun.download_maestrov2Trio --maestro-root /path/to/maestro-v2.0.0
  python -m transkun.download_maestrov2Trio --download
"""

from __future__ import annotations

import argparse
import csv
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
DEFAULT_TRIO_CSV = Path("data") / "maestro-v2.0.0-Trio.csv"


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


def load_trio_rows(csv_path: Path) -> list[dict]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Trio CSV not found: {csv_path}")
    with csv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"midi_filename", "audio_filename"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"{csv_path} must have columns: midi_filename, audio_filename")
        rows = [row for row in reader if (row.get("audio_filename") or "").strip()]
    if not rows:
        raise ValueError(f"No trio rows found in {csv_path}")
    return rows


def trio_rel_paths(rows: list[dict]) -> list[Path]:
    paths = []
    seen = set()
    for row in rows:
        for key in ("midi_filename", "audio_filename"):
            rel = Path((row.get(key) or "").strip())
            if not rel.as_posix() or rel.as_posix() in seen:
                continue
            seen.add(rel.as_posix())
            paths.append(rel)
    return paths


def collect_trio_files(maestro_root: Path, rows: list[dict]) -> list[Path]:
    files = []
    missing = []
    for rel in trio_rel_paths(rows):
        src = maestro_root / rel
        if src.is_file():
            files.append(src)
        else:
            missing.append(str(rel))
    if missing:
        raise FileNotFoundError(
            "Missing trio files in {}:\n  {}".format(maestro_root, "\n  ".join(missing))
        )
    return files


def chamber_dest_complete(dest: Path, rows: list[dict]) -> bool:
    if not dest.is_dir():
        return False
    stems = {p.stem for p in dest.iterdir() if p.is_file()}
    expected = {Path(row["audio_filename"]).stem for row in rows}
    if not expected.issubset(stems):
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


def resolve_maestro_root(args, data_root: Path) -> Path:
    if args.maestro_root:
        maestro_root = Path(args.maestro_root)
        if not maestro_root.is_dir():
            raise FileNotFoundError(f"MAESTRO v2 root not found: {maestro_root}")
        return find_maestro_v2_root(maestro_root) or maestro_root

    existing = find_maestro_v2_root(data_root)
    if existing is not None and not args.download:
        return existing

    if not args.download:
        raise FileNotFoundError(
            "MAESTRO v2 was not downloaded. Pass an extracted folder:\n"
            "  python -m transkun.download_maestrov2Trio --maestro-root /path/to/maestro-v2.0.0\n"
            "Or download explicitly:\n"
            "  python -m transkun.download_maestrov2Trio --download"
        )

    zip_path = Path(args.zip) if args.zip else data_root / "maestro-v2.0.0.zip"
    print(f"Downloading MAESTRO v2 from {MAESTRO_V2_URL}")
    print("Archive is about 103GB.")
    if not zip_path.is_file() or args.force:
        download_with_resume(MAESTRO_V2_URL, zip_path)
    else:
        print(f"Using existing zip: {zip_path}")
    maestro_root = extract_maestro_v2(zip_path, data_root)
    return find_maestro_v2_root(maestro_root.parent) or maestro_root


def main(argv=None) -> int:
    root = repo_root()
    parser = argparse.ArgumentParser(
        description="Copy the six chamber-trio recordings listed in maestro-v2.0.0-Trio.csv."
    )
    parser.add_argument("--data-root", default=str(root / "data"))
    parser.add_argument(
        "--trio-csv",
        default=str(root / DEFAULT_TRIO_CSV),
        help="CSV of trio rows (default: data/maestro-v2.0.0-Trio.csv)",
    )
    parser.add_argument("--zip", default="", help="Destination zip path (default: data/maestro-v2.0.0.zip)")
    parser.add_argument(
        "--maestro-root",
        default="",
        help="Existing extracted MAESTRO v2 root. Skips download and copies the trio rows from this folder.",
    )
    parser.add_argument(
        "--chamber-dir",
        default="",
        help="Folder for the six chamber files (default: data/maestrov2Trio)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download MAESTRO v2 if --maestro-root is not given and the dataset is not already extracted",
    )
    parser.add_argument("--force", action="store_true", help="Re-copy even if files exist")
    args = parser.parse_args(argv)

    data_root = Path(args.data_root)
    chamber_dir = Path(args.chamber_dir) if args.chamber_dir else data_root / "maestrov2Trio"
    rows = load_trio_rows(Path(args.trio_csv))

    if chamber_dest_complete(chamber_dir, rows) and not args.force:
        print(f"Chamber files already found at {chamber_dir}")
        return 0

    maestro_root = resolve_maestro_root(args, data_root)
    files = collect_trio_files(maestro_root, rows)
    copy_chamber_files(files, chamber_dir)
    print(f"Chamber files ready: {chamber_dir} ({len(files)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
