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


def repo_root():
    return Path(__file__).resolve().parent.parent


def dataset_audio_root(dataset):
    if dataset == "PCD-K":
        return repo_root() / "data" / dataset
    return Path("..") / dataset


def dataset_snrs(dataset):
    if dataset == "PCD-K":
        return [""]
    return ["snr0dB"]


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

    if "MAESTROv2" in audioPath:
        if "SEP" in audioPath:
            return glob(os.path.join(audioPath, "*sep_piano.wav"))
        return glob(os.path.join(audioPath, "*.wav"))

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

    raise ValueError(f"Unsupported dataset in audioPath: {audioPath}")


def output_midi_path(audioPath, outPath, wav_path, upper=False):
    base = os.path.basename(wav_path)
    if "KRAISLER" in audioPath:
        if upper:
            return os.path.join(outPath, base.replace("PF.wav", "PF.mid"))
        return os.path.join(outPath, base.replace("mix.wav", "PF.mid"))
    return os.path.join(outPath, base.replace(".wav", ".mid"))


def main():
    parser = argparse.ArgumentParser(description="Batch-transcribe mixed audio to MIDI.")
    parser.add_argument("dataset", help="Dataset name, e.g. PCD-K or MAESTROv2_Chamber_44100")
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
    dataset = args.dataset
    snrs = dataset_snrs(dataset)

    confPath = "transkun/pretrained/2.0_phase.conf"
    weightPath = "runs/model.pt"    
    weightPath = 'runs/maestro_symphony_duet_Rmix_seed42_lr_nIter500000_lr_max_4e-4_lambda100_pedals_cand5.pt'
    weightPath = 'runs/maestro_symphony_duet_Rmix_seed42_lr_nIter500000_lr_max_4e-4_wopedal_lambda100_shuffle.pt'
    weightPath = 'runs/pretrainedTranskunPhase.pt'
    
    upper = False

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

    for snr in snrs:
        print(snr)
        audioPath = str(dataset_audio_root(dataset) / snr) if snr else str(dataset_audio_root(dataset))
        outPath = f"result_{dataset}/{snr}"

        print(audioPath)

        if not os.path.exists(audioPath):
            raise FileNotFoundError(f"Audio path does not exist: {audioPath}")

        if not os.path.isdir(audioPath):
            fs, audio = readAudio(audioPath)
            audio = resample_if_needed(audio, fs, model.fs)
            x = torch.from_numpy(audio).to(device)
            notesEst = model.transcribe(
                x,
                stepInSecond=args.segmentHopSize,
                segmentSizeInSecond=args.segmentSize,
                discardSecondHalf=False,
            )
            writeMidi(notesEst).write(outPath)
            continue

        paths = collect_audio_paths(audioPath, upper=upper)
        if not paths:
            raise FileNotFoundError(f"No audio files found in {audioPath}")
        assert not os.path.isfile(outPath)
        os.makedirs(outPath, exist_ok=True)

        for wav_path in tqdm(paths):
            fs, audio = readAudio(wav_path)
            audio = resample_if_needed(audio, fs, model.fs)
            x = torch.from_numpy(audio).to(device)
            notesEst = model.transcribe(
                x,
                stepInSecond=args.segmentHopSize,
                segmentSizeInSecond=args.segmentSize,
                discardSecondHalf=False,
            )
            outfn = output_midi_path(audioPath, outPath, wav_path, upper=upper)
            writeMidi(notesEst).write(outfn)


if __name__ == "__main__":
    main()
