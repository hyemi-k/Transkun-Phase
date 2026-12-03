import argparse
import os
from glob import glob
from pathlib import Path

import moduleconf
import numpy as np
import torch
from tqdm import tqdm

from .Data import writeMidi

# os.environ["CUDA_VISIBLE_DEVICES"] = "0"


DATA_DATASETS = {"PCD-K", "maestrov2Trio"}
AUDIO_EXTS = {".wav"}


def repo_root():
    return Path(__file__).resolve().parent.parent


def dataset_audio_root(dataset):
    if dataset in DATA_DATASETS:
        return repo_root() / "data" / dataset
    return Path("..") / dataset


def readAudio(path, normalize=True):
    import pydub

    audio = pydub.AudioSegment.from_file(path)
    y = np.array(audio.get_array_of_samples())
    y = y.reshape(-1, audio.channels)
    if normalize:
        y = np.float32(y) / 2**15
    return audio.frame_rate, y


def resample_if_needed(audio, fs, target_fs):
    if fs == target_fs:
        return audio
    import soxr

    return soxr.resample(audio, fs, target_fs)


def collect_audio_paths(audioPath, upper=False):
    if "KRAISLER" in audioPath:
        if upper:
            return glob(os.path.join(audioPath, "*PF.wav"))
        if "SEP" in audioPath:
            return glob(os.path.join(audioPath, "*sep_piano.wav"))
        return glob(os.path.join(audioPath, "*mix.wav"))

    if "PCDD" in audioPath:
        if upper:
            return glob(os.path.join(audioPath, "*P_AMT*.wav"))
        if "SEP" in audioPath:
            return glob(os.path.join(audioPath, "*sep_piano.wav"))
        return glob(os.path.join(audioPath, "*MIX*.wav"))

    if "maestrov2Trio" in audioPath or "MAESTROv2" in audioPath:
        if "SEP" in audioPath:
            return glob(os.path.join(audioPath, "*sep_piano.wav"))
        return sorted(glob(os.path.join(audioPath, "*.wav")))

    if "thePCD" in audioPath:
        if upper:
            return glob(os.path.join(audioPath, "*_P*.wav"))
        return glob(os.path.join(audioPath, "*_OP*.wav"))

    if "PCD-K" in audioPath:
        if upper:
            return sorted(glob(os.path.join(audioPath, "*_P.wav")))
        return sorted(
            glob(os.path.join(audioPath, "*_MIX.wav"))
            + glob(os.path.join(audioPath, "*_MIX_reverb.wav"))
        )

    return collect_generic_wavs(audioPath)


def collect_generic_wavs(audioPath):
    folder = Path(audioPath)
    return sorted(str(p) for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)


def output_midi_path(audioPath, outPath, wav_path, upper=False):
    base = os.path.basename(wav_path)
    if "KRAISLER" in audioPath:
        if upper:
            return os.path.join(outPath, base.replace("PF.wav", "PF.mid"))
        return os.path.join(outPath, base.replace("mix.wav", "PF.mid"))
    return os.path.join(outPath, Path(base).with_suffix(".mid").name)


def load_model(confPath, weightPath, device):
    print(weightPath)
    confManager = moduleconf.parseFromFile(confPath)
    TranskunPhase = confManager["Model"].module.TranskunPhase
    conf = confManager["Model"].config

    checkpoint = torch.load(weightPath, map_location=device, weights_only=False)
    if "bestIter" in checkpoint:
        print(checkpoint["bestIter"])

    model = TranskunPhase(conf=conf).to(device)
    if "best_state_dict" not in checkpoint:
        model.load_state_dict(checkpoint["state_dict"], strict=False)
    else:
        print("best")
        model.load_state_dict(checkpoint["best_state_dict"], strict=False)
    model.eval()
    torch.set_grad_enabled(False)
    return model


def transcribe_wav(model, wav_path, out_midi, segmentHopSize, segmentSize):
    fs, audio = readAudio(wav_path)
    audio = resample_if_needed(audio, fs, model.fs)
    x = torch.from_numpy(audio).to(next(model.parameters()).device)
    notesEst = model.transcribe(
        x,
        stepInSecond=segmentHopSize,
        segmentSizeInSecond=segmentSize,
        discardSecondHalf=False,
    )
    Path(out_midi).parent.mkdir(parents=True, exist_ok=True)
    writeMidi(notesEst).write(str(out_midi))


def resolve_generic_jobs(input_path, out_arg):
    input_path = Path(input_path)
    if input_path.is_file():
        if input_path.suffix.lower() not in AUDIO_EXTS:
            raise ValueError(f"Expected a .wav file: {input_path}")
        if out_arg:
            out = Path(out_arg)
            midi = out / f"{input_path.stem}.mid" if out.is_dir() or str(out_arg).endswith(os.sep) else out
        else:
            midi = Path("result") / f"{input_path.stem}.mid"
        return [(str(input_path), str(midi))]

    if input_path.is_dir():
        wavs = collect_generic_wavs(input_path)
        if not wavs:
            raise FileNotFoundError(f"No wav files found in {input_path}")
        out_dir = Path(out_arg) if out_arg else Path("result") / input_path.name
        return [(wav, str(out_dir / f"{Path(wav).stem}.mid")) for wav in wavs]

    raise FileNotFoundError(f"Audio path does not exist: {input_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe a named test set, a wav file, or a folder of wav files to MIDI."
    )
    parser.add_argument(
        "input",
        help="PCD-K, maestrov2Trio, a .wav file, or a folder of .wav files",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Output .mid file or folder. Default: result/<stem>.mid, result/<dir>/, or result/<dataset>/",
    )
    parser.add_argument(
        "--weightPath",
        default="runs/model.pt",
        help="Checkpoint path (default: runs/model.pt)",
    )
    parser.add_argument("--device", default="cuda", nargs="?", help="Computation device (default: cuda)")
    parser.add_argument(
        "--segmentHopSize",
        type=float,
        required=False,
        help="Segment hop size in seconds (default: model conf)",
    )
    parser.add_argument(
        "--segmentSize",
        type=float,
        required=False,
        help="Segment size in seconds (default: model conf)",
    )
    args = parser.parse_args()
    device = args.device

    confPath = "transkun/pretrained/2.0_phase.conf"
    model = load_model(confPath, args.weightPath, device)

    if args.input in DATA_DATASETS:
        audioPath = str(dataset_audio_root(args.input))
        outPath = args.out or str(Path("result") / args.input)
        #print(audioPath)
        if not os.path.isdir(audioPath):
            raise FileNotFoundError(f"Audio path does not exist: {audioPath}")
        paths = collect_audio_paths(audioPath)
        if not paths:
            raise FileNotFoundError(f"No audio files found in {audioPath}")
        os.makedirs(outPath, exist_ok=True)
        jobs = [(wav, output_midi_path(audioPath, outPath, wav)) for wav in paths]
    else:
        jobs = resolve_generic_jobs(args.input, args.out)

    for wav_path, out_midi in tqdm(jobs):
        #print(f"{wav_path} -> {out_midi}")
        transcribe_wav(model, wav_path, out_midi, args.segmentHopSize, args.segmentSize)


if __name__ == "__main__":
    main()
