# TransKun Duet — Piano Transcription from Mixed Audio

Automatic Music Transcription (AMT) for **piano notes (and pedals)** from **piano + orchestra / accompaniment** mixtures.

This repository is based on [TransKun](https://github.com/yujia-yan/transkun) and extends it with phase-based onset enhancement for piano transcription in ensemble settings.

This repository contains a cleaned release of a TransKun-based duet training / inference / evaluation pipeline with:

- Transformer + Semi-CRF interval decoding
- Phase-based onset prior (`onsetPriorLambda = 100`)
- Training mixes piano (MAESTRO) with accompaniment tracks on the fly

## Requirements

- Python 3.9+ (recommended)
- CUDA-capable GPU (for training / fast inference)
- Main packages:

```text
torch
moduleconf
mir_eval
pretty_midi
pydub
librosa
numpy
scipy
tqdm
soxr
tensorboard
torch_optimizer
ncls
```

Install example:

```bash
pip install -r requirements.txt
```

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── data/
│   └── symphony_youtube.tsv           # 20 Symphony YouTube videos
└── transkun/
    ├── download_data.py               # MAESTRO + Symphony download
    ├── train_maestro_symphony.py      # training (on-the-fly crops)
    ├── transcribe_directory.py        # batch transcription
    ├── computeMetrics_all_methods.py  # evaluation
    ├── ModelTransformer.py            # model
    ├── Data.py                        # dataset / mixing
    ├── Evaluation.py
    ├── TrainUtil.py
    ├── LayersTransformer.py
    ├── CRF/
    └── pretrained/
        ├── 2.0_phase.conf             # phase model config (lambda=100)
        └── 2.0.conf
```

## Default experiment setting

| Item | Value |
|------|--------|
| Mixing | RMS mix, piano : accompaniment ≈ 1 : 0.5–1.5 |
| Seed | 42 |
| Max learning rate | 4e-4 |
| Training iterations | 500,000 |
| Onset prior λ | 100 (`2.0_phase.conf`) |
| Sample rate | 44.1 kHz |

## Usage

Run commands from the repository root (so `python -m transkun.*` works).

### 0) Download data

Training reads **full tracks** and crops a random 16-second window at load time. Do not pre-split wav files.

```bash
# Requires ffmpeg on PATH. Symphony download also needs yt-dlp.
pip install -r requirements.txt
python -m transkun.download_data
```

- MAESTRO v3 zip (~101GB) from [the official dataset page](https://magenta.withgoogle.com/datasets/maestro#v300)
- After extract, **2017/2018 wavs are converted in place to 44.1 kHz** (those years are 48 kHz). Other years are left as-is.
- Symphony YouTube list (20 videos): `data/symphony_youtube.tsv`
- Rows with `segment_durations` in `data/symphony_youtube.tsv` are cut at those lengths; the last part always runs to EOF
- Outputs: `data/maestro-v3.0.0/`, `data/symphony/audio/*.wav`

Skip one source if it is already present:

```bash
python -m transkun.download_data --skip-maestro
python -m transkun.download_data --skip-symphony
```

Already-extracted MAESTRO (check sample rates, convert 2017/2018 if needed):

```bash
python -m transkun.download_data --skip-maestro --skip-symphony \
  --maestro-root=/media/user/Disk4TB2/amt/maestro-v3.0.0
```

### 1) Train

```bash
python -m transkun.train_maestro_symphony runs/model.pt
```

Defaults: `2.0_phase.conf`, `nProcess=1`, and the `download_data.py` folders (`data/maestro-v3.0.0`, `data/symphony/audio`). For two GPUs: `--nProcess=2`.

On first train, MIDI notes are indexed into `data/cache/maestro_v3_{train,validation}.pickle`. Audio is still cropped on the fly; those pickles are labels only.

### 2) Download the pretrained checkpoint

Weights are not in git. Download the checkpoint and place it at `runs/pretrainedTranskunPhase.pt`. Transcription loads that file with `transkun/pretrained/2.0_phase.conf`.

https://zenodo.org/records/RECORD_ID/files/pretrainedTranskunPhase.pt?download=1

`RECORD_ID` is a placeholder. After the Zenodo upload, replace it in this section.

### 3) Transcribe

```bash
python -m transkun.transcribe_directory PCD-K
```

- Input audio: `data/PCD-K/`
- Checkpoint: `runs/pretrainedTranskunPhase.pt`
- Output MIDI: `result_PCD-K/`

The dataset name is the same positional argument as `computeMetrics`. You can change the weight path near the top of `transkun/transcribe_directory.py`.

### 4) Evaluate

Evaluation is run with `--applyPedalExtensionOnEstimated`, so estimated MIDI notes are extended by sustain pedal before scoring.

```bash
python -m transkun.computeMetrics PCD-K --applyPedalExtensionOnEstimated
```

- Estimated MIDI: `./result_PCD-K/`
- Ground truth: `data/PCD-K/`
- Metrics: `metric_PCD-K/`

## Notes

- Model weights (`.pt`) are not in git. Download the pretrained checkpoint from the link above and place it at `runs/pretrainedTranskunPhase.pt`, or train your own checkpoint under `runs/`. Raw datasets and result folders are also not included.
- Training defaults to the `download_data.py` output folders (`data/maestro-v3.0.0`, `data/symphony/audio`). Evaluation defaults to `data/PCD-K` for ground truth and `result_PCD-K/` for estimated MIDI.

## License

The code in this repository is released under the [MIT License](LICENSE).

This does **not** include the datasets. MAESTRO v3 is provided by Google under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) ([dataset page](https://magenta.withgoogle.com/datasets/maestro)). You download it yourself with `download_data.py`; it is not shipped in this repo. Use of MAESTRO must follow that license (attribution, non-commercial, share-alike). Symphony YouTube audio and evaluation sets (e.g. MAESTROv2_Chamber) likewise remain under their original terms.
