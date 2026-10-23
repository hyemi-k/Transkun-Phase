"""Download and extract PCD-K from Zenodo.

Source: https://zenodo.org/records/21528883
License: CC BY-NC 4.0. The zip is not shipped in this repo.

Examples:
  python -m transkun.download_pcd_k
  python -m transkun.download_pcd_k --force
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

from .download_data import download_with_resume, extract_zip, repo_root

PCDK_URL = "https://zenodo.org/records/21528883/files/PCD-K.zip?download=1"


def find_pcdk_root(data_root: Path) -> Path | None:
    direct = data_root / "PCD-K"
    if direct.is_dir() and any(direct.iterdir()):
        return direct
    matches = [p for p in data_root.glob("**/PCD-K") if p.is_dir()]
    if matches:
        return matches[0]
    return None


def zip_top_folder(zip_path: Path) -> str | None:
    with zipfile.ZipFile(zip_path) as zf:
        tops = {Path(name).parts[0] for name in zf.namelist() if name and not name.startswith("__")}
    if len(tops) == 1:
        return next(iter(tops)).rstrip("/")
    return None


def extract_pcdk(zip_path: Path, data_root: Path) -> Path:
    data_root.mkdir(parents=True, exist_ok=True)
    top = zip_top_folder(zip_path)
    if top == "PCD-K":
        extract_zip(zip_path, data_root)
        return data_root / "PCD-K"
    dest = data_root / "PCD-K"
    extract_zip(zip_path, dest)
    return dest


def main(argv=None) -> int:
    root = repo_root()
    parser = argparse.ArgumentParser(description="Download PCD-K from Zenodo.")
    parser.add_argument("--data-root", default=str(root / "data"))
    parser.add_argument("--zip", default="", help="Destination zip path (default: data/PCD-K.zip)")
    parser.add_argument("--force", action="store_true", help="Re-download even if extracted files exist")
    args = parser.parse_args(argv)

    data_root = Path(args.data_root)
    zip_path = Path(args.zip) if args.zip else data_root / "PCD-K.zip"

    existing = find_pcdk_root(data_root)
    if existing is not None and not args.force:
        print(f"PCD-K already found at {existing}")
        return 0

    print(f"Downloading PCD-K from {PCDK_URL}")
    if not zip_path.is_file() or args.force:
        download_with_resume(PCDK_URL, zip_path)
    else:
        print(f"Using existing zip: {zip_path}")

    pcdk_root = extract_pcdk(zip_path, data_root)
    if not pcdk_root.is_dir() or not any(pcdk_root.iterdir()):
        raise FileNotFoundError(f"Could not find PCD-K files under {data_root} after extraction")
    print(f"PCD-K ready: {pcdk_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
