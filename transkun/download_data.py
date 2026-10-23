"""Download MAESTRO v3 and Symphony YouTube audio for on-the-fly mixed training.

Does not pre-split audio into 16-second clips. Training crops windows at load time.

Examples:
  python -m transkun.download_data
  python -m transkun.download_data --skip-maestro
  python -m transkun.download_data --skip-symphony
  python -m transkun.download_data --skip-maestro --skip-symphony --maestro-root /path/to/maestro-v3.0.0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import urllib.request
import wave
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm


MAESTRO_URL = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip"
)
MAESTRO_SHA256 = "6680fea5be2339ea15091a249fbd70e49551246ddbd5ca50f1b2352c08c95291"
YOUTUBE_WATCH = "https://www.youtube.com/watch?v={video_id}"
TARGET_SR = 44100
TARGET_CHANNELS = 2
MAESTRO_RESAMPLE_YEARS = ("2017", "2018")


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def parse_symphony_list(tsv_path: Path) -> list[dict]:
    if not tsv_path.is_file():
        raise FileNotFoundError(f"Symphony list not found: {tsv_path}")

    entries = []
    with tsv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"composer", "title", "video_id", "duration", "segment_durations"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"{tsv_path} must be TSV with columns: composer, title, video_id, duration, segment_durations"
            )
        for row in reader:
            video_id = (row.get("video_id") or "").strip()
            if not video_id or video_id.startswith("#"):
                continue
            raw_segments = (row.get("segment_durations") or "").strip()
            segment_durations = [part.strip() for part in raw_segments.split(",") if part.strip()]
            entries.append(
                {
                    "composer": (row.get("composer") or "").strip(),
                    "title": (row.get("title") or "").strip(),
                    "video_id": video_id,
                    "duration": (row.get("duration") or "").strip(),
                    "segment_durations": segment_durations,
                    "url": YOUTUBE_WATCH.format(video_id=video_id),
                }
            )
    if not entries:
        raise ValueError(f"No videos found in {tsv_path}")
    return entries


def download_with_resume(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.is_file() else 0

    headers = {}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        print(f"Resuming {dest.name} from byte {existing}")

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as resp:
        total_from_server = resp.headers.get("Content-Length")
        if resp.status == 206:
            total = existing + int(total_from_server) if total_from_server else None
            mode_flag = "ab"
        else:
            existing = 0
            total = int(total_from_server) if total_from_server else None
            mode_flag = "wb"

        with part.open(mode_flag) as out, tqdm(
            total=total,
            initial=existing,
            unit="B",
            unit_scale=True,
            desc=dest.name,
        ) as pbar:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                pbar.update(len(chunk))

    part.replace(dest)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    print(f"Extracting {zip_path} -> {out_dir} (this can take a while)")
    out_dir.mkdir(parents=True, exist_ok=True)
    unzip = shutil.which("unzip")
    if unzip:
        subprocess.run([unzip, "-o", str(zip_path), "-d", str(out_dir)], check=True)
        return
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)


def find_maestro_root(data_root: Path) -> Path | None:
    direct = data_root / "maestro-v3.0.0"
    csv_path = direct / "maestro-v3.0.0.csv"
    if csv_path.is_file():
        return direct
    matches = list(data_root.rglob("maestro-v3.0.0.csv"))
    if matches:
        return matches[0].parent
    return None


def require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg to convert YouTube audio to 44.1 kHz wav.")
    return ffmpeg


def parse_hms(value: str) -> float | None:
    text = (value or "").strip().lower()
    if not text or text in {"end", "eof"}:
        return None
    parts = text.split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"Invalid duration: {value}") from exc
    if len(nums) == 3:
        hours, minutes, seconds = nums
    elif len(nums) == 2:
        hours = 0
        minutes, seconds = nums
    elif len(nums) == 1:
        return float(nums[0])
    else:
        raise ValueError(f"Invalid duration: {value}")
    return float(hours * 3600 + minutes * 60 + seconds)


def parse_pcm_wav(path: Path) -> dict:
    """Read PCM wav params, including files whose 32-bit RIFF/data sizes overflowed."""
    path = Path(path)
    file_size = path.stat().st_size
    with path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12:
            raise ValueError(f"Too small to be wav: {path}")
        _riff, _riff_size, wave_id = struct.unpack("<4sI4s", header)
        if wave_id != b"WAVE":
            raise ValueError(f"Not a WAVE file: {path}")
        fs = n_channels = sampwidth = None
        data_offset = None
        data_size = None
        while True:
            chunk_hdr = f.read(8)
            if len(chunk_hdr) < 8:
                break
            chunk_id, chunk_size = struct.unpack("<4sI", chunk_hdr)
            if chunk_id == b"fmt ":
                fmt = f.read(chunk_size)
                if chunk_size % 2:
                    f.read(1)
                if len(fmt) < 16:
                    raise ValueError(f"Bad fmt chunk: {path}")
                _fmt, n_channels, fs, _byte_rate, _block, bits = struct.unpack_from("<HHIIHH", fmt)
                sampwidth = bits // 8
            elif chunk_id == b"data":
                data_offset = f.tell()
                data_size = chunk_size
                break
            else:
                skip = chunk_size + (chunk_size % 2)
                f.seek(skip, os.SEEK_CUR)
        if data_offset is None or fs is None or n_channels is None or sampwidth is None:
            raise ValueError(f"Missing fmt/data in {path}")
        actual = max(0, file_size - data_offset)
        if data_size == 0xFFFFFFFF or actual > data_size:
            data_size = actual
        n_samples = data_size // (n_channels * sampwidth)
        return {
            "fs": int(fs),
            "n_channels": int(n_channels),
            "sampwidth": int(sampwidth),
            "n_samples": int(n_samples),
            "duration": n_samples / fs if fs else 0.0,
            "data_offset": int(data_offset),
            "data_size": int(data_size),
        }


def probe_wav(path: Path) -> dict | None:
    try:
        return parse_pcm_wav(path)
    except Exception:
        pass
    try:
        with wave.open(str(path), "rb") as wf:
            fs = wf.getframerate()
            n_channels = wf.getnchannels()
            n_samples = wf.getnframes()
            sampwidth = wf.getsampwidth()
        return {
            "fs": fs,
            "n_channels": n_channels,
            "n_samples": n_samples,
            "sampwidth": sampwidth,
            "duration": n_samples / fs if fs else 0.0,
        }
    except Exception:
        return None


def list_symphony_parts(audio_dir: Path, video_id: str) -> list[Path]:
    return sorted(Path(audio_dir).glob(f"{video_id}_part[0-9][0-9].wav"))


def write_pcm_wav_slice(src: Path, dst: Path, meta: dict, t0: float, t1: float) -> None:
    fs = meta["fs"]
    n_channels = meta["n_channels"]
    sampwidth = meta["sampwidth"]
    frame_bytes = n_channels * sampwidth
    start_frame = max(0, int(round(t0 * fs)))
    end_frame = min(meta["n_samples"], int(round(t1 * fs)))
    if end_frame <= start_frame:
        raise ValueError(f"Empty slice {t0:.3f}-{t1:.3f} for {src}")
    n_frames = end_frame - start_frame
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.wav")
    with src.open("rb") as inf, wave.open(str(tmp), "wb") as out:
        out.setnchannels(n_channels)
        out.setsampwidth(sampwidth)
        out.setframerate(fs)
        inf.seek(meta["data_offset"] + start_frame * frame_bytes)
        remaining = n_frames * frame_bytes
        while remaining > 0:
            chunk = inf.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            out.writeframesraw(chunk)
            remaining -= len(chunk)
    tmp.replace(dst)


def split_wav_by_durations(wav_path: Path, duration_tokens: list[str]) -> list[Path]:
    wav_path = Path(wav_path)
    video_id = wav_path.stem
    audio_dir = wav_path.parent
    n_parts = len(duration_tokens)
    existing = list_symphony_parts(audio_dir, video_id)
    if existing and len(existing) == n_parts and not wav_path.is_file():
        print(f"Using existing split parts for {video_id}: {len(existing)} files")
        return existing

    meta = parse_pcm_wav(wav_path)
    starts = [0.0]
    t = 0.0
    for token in duration_tokens[:-1]:
        length = parse_hms(token)
        if length is None or length <= 0:
            raise ValueError(f"Non-final segment duration must be > 0: {token}")
        t += length
        if t >= meta["duration"]:
            raise ValueError(
                f"{wav_path.name}: split at {t:.3f}s is past file duration {meta['duration']:.3f}s"
            )
        starts.append(t)
    ends = starts[1:] + [meta["duration"]]

    for old in existing:
        old.unlink()

    part_paths = []
    print(f"Splitting {wav_path.name} into {n_parts} parts (last part to EOF, {meta['duration']:.1f}s)")
    for i, (t0, t1) in enumerate(zip(starts, ends), start=1):
        part_path = audio_dir / f"{video_id}_part{i:02d}.wav"
        print(f"  {part_path.name}  {t0/60:.2f}-{t1/60:.2f} min ({t1 - t0:.1f}s)")
        write_pcm_wav_slice(wav_path, part_path, meta, t0, t1)
        part_paths.append(part_path)

    wav_path.unlink()
    print(f"Removed original {wav_path.name}")
    return part_paths


def iter_maestro_wavs(maestro_root: Path):
    maestro_root = Path(maestro_root)
    year_dirs = sorted(
        p for p in maestro_root.iterdir() if p.is_dir() and p.name.isdigit()
    )
    for year_dir in year_dirs:
        for wav in sorted(year_dir.glob("*.wav")):
            yield year_dir.name, wav


def check_maestro_sample_rates(maestro_root: Path) -> list[Path]:
    maestro_root = Path(maestro_root)
    wavs = list(iter_maestro_wavs(maestro_root))
    if not wavs:
        raise FileNotFoundError(f"No year/*.wav files found under {maestro_root}")

    by_year = defaultdict(Counter)
    mismatch = []
    unreadable = []
    print(f"Checking MAESTRO sample rates in {maestro_root} ({len(wavs)} wavs)")
    for year, wav in tqdm(wavs, desc="Check MAESTRO sample rate"):
        info = probe_wav(wav)
        if info is None:
            unreadable.append(wav)
            by_year[year]["unreadable"] += 1
            continue
        by_year[year][info["fs"]] += 1
        if info["fs"] != TARGET_SR:
            mismatch.append(wav)

    print("MAESTRO sample-rate summary (year -> Hz: count)")
    for year in sorted(by_year):
        parts = ", ".join(
            f"{fs}={cnt}" for fs, cnt in sorted(by_year[year].items(), key=lambda x: str(x[0]))
        )
        print(f"  {year}: {parts}")

    if unreadable:
        print(f"Unreadable wavs: {len(unreadable)}")
        for path in unreadable[:10]:
            print(f"    {path}")
        if len(unreadable) > 10:
            print(f"    ... {len(unreadable) - 10} more")

    if mismatch:
        years = sorted({p.parent.name for p in mismatch})
        print(f"{len(mismatch)} wavs are not {TARGET_SR} Hz (years: {', '.join(years)})")
    else:
        print(f"All readable wavs are {TARGET_SR} Hz")
    return mismatch


def resample_maestro_wavs(wavs: list[Path]) -> None:
    ffmpeg = require_ffmpeg()
    converted = 0
    failed = 0
    print(f"Resampling {len(wavs)} MAESTRO wavs to {TARGET_SR} Hz")
    for wav in tqdm(wavs, desc="MAESTRO -> 44.1 kHz"):
        try:
            convert_to_wav_44100_stereo(ffmpeg, wav, wav)
            converted += 1
        except Exception as exc:
            failed += 1
            print(f"FAILED {wav}: {exc}")
    print(f"MAESTRO resample done: converted={converted}, failed={failed}")


def ensure_maestro_44100(maestro_root: Path, skip_resample: bool = False) -> None:
    mismatch = check_maestro_sample_rates(maestro_root)
    if skip_resample:
        return
    if not mismatch:
        return
    resample_years = {p.parent.name for p in mismatch}
    unexpected = sorted(resample_years - set(MAESTRO_RESAMPLE_YEARS))
    if unexpected:
        print(
            f"Warning: non-{TARGET_SR} Hz files outside 2017/2018: {', '.join(unexpected)}"
        )
    resample_maestro_wavs(mismatch)
    leftover = check_maestro_sample_rates(maestro_root)
    if leftover:
        raise RuntimeError(
            f"{len(leftover)} wavs are still not {TARGET_SR} Hz after conversion"
        )


def convert_to_wav_44100_stereo(ffmpeg: str, src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.wav")
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src),
        "-ar",
        str(TARGET_SR),
        "-ac",
        str(TARGET_CHANNELS),
        "-sample_fmt",
        "s16",
        str(tmp),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tmp.replace(dst)


def download_youtube_wav(entry: dict, audio_dir: Path, ffmpeg: str) -> Path:
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is required. Install with: pip install yt-dlp") from exc

    audio_dir.mkdir(parents=True, exist_ok=True)
    video_id = entry["video_id"]
    final_wav = audio_dir / f"{video_id}.wav"
    info = probe_wav(final_wav)
    if info and info["fs"] == TARGET_SR and info["n_channels"] == TARGET_CHANNELS and info["sampwidth"] == 2:
        print(f"Already present: {final_wav.name}")
        return final_wav

    outtmpl = str(audio_dir / f"{video_id}.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": False,
        "noprogress": False,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([entry["url"]])

    src = None
    for path in sorted(audio_dir.glob(f"{video_id}.*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if path.suffix.lower() in {".part", ".ytdl"}:
            continue
        src = path
        if path.suffix.lower() != ".wav":
            break
    if src is None:
        raise FileNotFoundError(f"yt-dlp did not produce a file for {video_id}")

    convert_to_wav_44100_stereo(ffmpeg, src, final_wav)
    if src.resolve() != final_wav.resolve() and src.suffix.lower() != ".wav":
        try:
            src.unlink()
        except OSError:
            pass
    return final_wav


def write_symphony_manifest(entries: list[dict], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "video_id",
        "composer",
        "title",
        "duration_meta",
        "url",
        "path",
        "fs",
        "n_samples",
        "n_channels",
        "duration",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in entries:
            writer.writerow(row)


def download_maestro(args) -> Path:
    data_root = Path(args.data_root)
    url = MAESTRO_URL
    zip_path = Path(args.maestro_zip) if args.maestro_zip else data_root / "maestro-v3.0.0.zip"

    existing = find_maestro_root(data_root)
    if existing is not None and not args.force_maestro:
        print(f"MAESTRO v3 already found at {existing}")
        ensure_maestro_44100(existing, skip_resample=args.skip_maestro_resample)
        return existing

    print(f"Downloading MAESTRO v3 from {url}")
    print("Archive is about 101GB. Source: https://magenta.withgoogle.com/datasets/maestro#v300")
    if not zip_path.is_file() or args.force_maestro:
        download_with_resume(url, zip_path)
    else:
        print(f"Using existing zip: {zip_path}")

    if args.verify_hash:
        print("Computing SHA256 (this reads the whole 101GB file)...")
        digest = sha256_file(zip_path)
        if digest != MAESTRO_SHA256:
            raise RuntimeError(f"SHA256 mismatch for {zip_path}: {digest} != {MAESTRO_SHA256}")
        print("SHA256 OK")

    extract_zip(zip_path, data_root)
    maestro_root = find_maestro_root(data_root)
    if maestro_root is None:
        raise FileNotFoundError(
            f"Could not find maestro-v3.0.0.csv under {data_root} after extraction"
        )
    ensure_maestro_44100(maestro_root, skip_resample=args.skip_maestro_resample)
    print(f"MAESTRO v3 ready: {maestro_root}")
    return maestro_root


def download_symphony(args) -> Path:
    ffmpeg = require_ffmpeg()
    tsv_path = Path(args.symphony_list)
    audio_dir = Path(args.symphony_audio)
    manifest_path = Path(args.symphony_manifest)
    failed_path = audio_dir.parent / "failed.txt"

    entries = parse_symphony_list(tsv_path)
    print(f"Downloading {len(entries)} Symphony videos from {tsv_path}")

    failed = []
    manifest_rows = []
    for entry in entries:
        try:
            video_id = entry["video_id"]
            original = audio_dir / f"{video_id}.wav"
            tokens = entry["segment_durations"]
            existing_parts = list_symphony_parts(audio_dir, video_id)
            if tokens and existing_parts and len(existing_parts) == len(tokens) and not original.is_file():
                wav_paths = existing_parts
                print(f"Already split: {video_id} ({len(wav_paths)} parts)")
            else:
                wav_path = download_youtube_wav(entry, audio_dir, ffmpeg)
                wav_paths = split_wav_by_durations(wav_path, tokens) if tokens else [wav_path]
            n_parts = len(wav_paths)
            for part_i, wav_path in enumerate(wav_paths, start=1):
                info = probe_wav(wav_path)
                if info is None:
                    raise RuntimeError(f"Invalid wav after conversion: {wav_path}")
                title = entry["title"]
                if n_parts > 1:
                    title = f"{title} (part {part_i:02d}/{n_parts:02d})"
                manifest_rows.append(
                    {
                        "video_id": video_id,
                        "composer": entry["composer"],
                        "title": title,
                        "duration_meta": entry["duration"],
                        "url": entry["url"],
                        "path": os.path.relpath(wav_path, start=repo_root()),
                        "fs": info["fs"],
                        "n_samples": info["n_samples"],
                        "n_channels": info["n_channels"],
                        "duration": f"{info['duration']:.3f}",
                    }
                )
        except Exception as exc:
            print(f"FAILED {entry['video_id']} ({entry['title']}): {exc}")
            failed.append(f"{entry['video_id']}\t{entry['url']}\t{exc}")

    write_symphony_manifest(manifest_rows, manifest_path)
    if failed:
        failed_path.write_text("\n".join(failed) + "\n", encoding="utf-8")
        print(f"Wrote {len(failed)} failures to {failed_path}")
    else:
        if failed_path.is_file():
            failed_path.unlink()

    print(f"Symphony manifest: {manifest_path} ({len(manifest_rows)} tracks)")
    if not manifest_rows:
        raise RuntimeError("No Symphony tracks were downloaded successfully.")
    return audio_dir


def main(argv=None) -> int:
    root = repo_root()
    parser = argparse.ArgumentParser(description="Download MAESTRO v3 and Symphony audio.")
    parser.add_argument("--data-root", default=str(root / "data"))
    parser.add_argument("--maestro-zip", default="")
    parser.add_argument(
        "--symphony-list",
        default=str(root / "data" / "symphony_youtube.tsv"),
        help="TSV with composer, title, video_id, duration, segment_durations",
    )
    parser.add_argument("--symphony-audio", default=str(root / "data" / "symphony" / "audio"))
    parser.add_argument("--symphony-manifest", default=str(root / "data" / "symphony" / "manifest.csv"))
    parser.add_argument(
        "--maestro-root",
        default="",
        help="Existing extracted MAESTRO v3 root (resample 2017/2018 in place)",
    )
    parser.add_argument("--skip-maestro", action="store_true")
    parser.add_argument("--skip-symphony", action="store_true")
    parser.add_argument(
        "--skip-maestro-resample",
        action="store_true",
        help="Do not convert MAESTRO 2017/2018 wavs to 44.1 kHz",
    )
    parser.add_argument("--force-maestro", action="store_true")
    parser.add_argument("--verify-hash", action="store_true", help="Verify MAESTRO zip SHA256")
    args = parser.parse_args(argv)

    if args.skip_maestro and args.skip_symphony and not args.maestro_root:
        print("Nothing to do.")
        return 0

    if args.maestro_root:
        ensure_maestro_44100(Path(args.maestro_root), skip_resample=args.skip_maestro_resample)
    if not args.skip_maestro:
        download_maestro(args)
    if not args.skip_symphony:
        download_symphony(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
