# Phase-based Onset Enhancement for Piano Transcription in Ensemble Settings

This repository provides the official implementation of our paper, **"Phase-Based Onset-Enhancement for Piano Transcription in Ensemble Settings,"** presented at the **27th International Society for Music Information Retrieval Conference (ISMIR 2026)**. The proposed model performs Automatic Music Transcription (AMT) of **piano notes and pedals** from **ensemble recordings containing piano**.

This repository builds on [TransKun](https://github.com/yujia-yan/transkun) with phase-based onset enhancement for piano transcription in ensemble settings. Models are trained on [MAESTRO v3](https://magenta.withgoogle.com/datasets/maestro#v300) mixed with Symphony audio, and evaluated on a [MAESTRO v2](https://magenta.withgoogle.com/datasets/maestro#v200) Trio subset and [PCD-K](https://zenodo.org/records/21528883).

## Requirements

- Python 3.10+ (recommended)
- CUDA-capable GPU (for training / fast inference). The default training setup (batch size 8, 16-second segments, one GPU) needs at least 16 GB of GPU memory. Inference needs less.

```bash
pip install -r requirements.txt
pip install torch==2.9.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128
```



## Usage for training from scratch



### 0) Prepare the MAESTRO v3 dataset (audio + MIDI) and the Symphony dataset (audio).

```bash
python -m transkun.download_data
```

This command performs the following setup:

- Downloads the MAESTRO v3 zip (~101GB) from [the official dataset page](https://magenta.withgoogle.com/datasets/maestro#v300).
- After extraction, converts the wav files in the 2017 and 2018 directories  to 44.1 kHz in place. Those years are 48 kHz in the original release.
- Downloads the Symphony audio listed in `data/symphony_youtube.tsv`.
- Splits long Symphony recordings when `segment_durations` is set in `data/symphony_youtube.tsv`. The Mozart symphonies collection is split because the source audio is very long; the last part always runs to EOF.
- Outputs: `data/maestro-v3.0.0/`, `data/symphony/audio/*.wav`

After this step, `data/` looks like this. `maestro-v3.0.0.zip` is left only if you downloaded the archive here.

```text
data/
├── symphony_youtube.tsv
├── maestro-v3.0.0.zip
├── maestro-v3.0.0/
│   ├── maestro-v3.0.0.csv
│   └── 2004/ ... 2018/          # year folders of wav + midi, 2017/2018 wavs converted to 44.1 kHz
└── symphony/
    ├── audio/
    │   └──  <video_id>.wav
    └── manifest.csv
```

Skip one source if it is already present:

```bash
python -m transkun.download_data --skip-maestro
python -m transkun.download_data --skip-symphony
```

Already-extracted MAESTRO v3 (check sample rates, convert 2017/2018 if needed):

```bash
python -m transkun.download_data --skip-maestro --skip-symphony \
  --maestro-root=/path/to/maestro-v3.0.0
```



### 1) Train

Run training and choose where to save the checkpoint. If omitted, the checkpoint is saved to `runs/model.pt`.

```bash
python -m transkun.train_maestro_symphony runs/model.pt
```

For two GPUs:

```bash
python -m transkun.train_maestro_symphony runs/model.pt --nProcess=2
```

- positional argument: output `.pt` path (default: `runs/model.pt`)
- `--modelConf`: model config (default: `transkun/pretrained/2.0_phase.conf`)
- `--datasetPath`: MAESTRO v3 root (default: `data/maestro-v3.0.0`)
- `--symphonyPath`: Symphony wav folder (default: `data/symphony/audio`)
- `--nProcess`: number of GPUs (default: `1`)

On the first run, MIDI notes are indexed into `data/cache/maestro_v3_{train,validation}.pickle`. 

**Note on Training Data Preparation**

For ease of use, the released code has been modified to randomly sample segments from each recording during training. However, in our experiments, we pre-segmented the dataset into fixed-length training samples before training. We recommend this approach for better model performance.

### 2) Evaluate for [PCD-K](https://zenodo.org/records/21528883)

The following commands download PCD-K, transcribe the mixed-audio wav files, and evaluate the estimated MIDI files against the piano-only ground truth.

```bash
python -m transkun.download_pcd_k
python -m transkun.transcribe PCD-K
python -m transkun.computeMetrics PCD-K --applyPedalExtensionOnEstimated
```

- `download_pcd_k` downloads PCD-K into `data/PCD-K`.
- `transcribe PCD-K` loads `runs/model.pt` by default, transcribes `*_MIX.wav` and `*_MIX_reverb.wav`, and writes MIDI files to `result/PCD-K/`. Use `--weightPath` to load another checkpoint.
- `computeMetrics PCD-K --applyPedalExtensionOnEstimated` extends estimated notes by sustain pedal before scoring, compares them with the matching `*_P.mid` files in `data/PCD-K/`, and writes metrics to `metric/PCD-K/`.



### 3) Evaluate for [MAESTRO v2](https://magenta.withgoogle.com/datasets/maestro#v200) Trio

`download_maestrov2Trio` is a small subset builder: it reads `data/maestro-v2.0.0-Trio.csv` and copies the six listed MAESTRO v2 chamber-trio wav/MIDI pairs into `data/maestrov2Trio`.

```bash
python -m transkun.download_maestrov2Trio
```

If MAESTRO v2 is already extracted somewhere else, use:

```bash
python -m transkun.download_maestrov2Trio --maestro-root /path/to/maestro-v2.0.0
```

- `--maestro-root`: existing extracted MAESTRO v2 root. Use this if MAESTRO v2 is not under `data/maestro-v2.0.0`.
- `--trio-csv`: CSV listing the six trio rows (default: `data/maestro-v2.0.0-Trio.csv`).
- `--chamber-dir`: output folder for the copied trio subset (default: `data/maestrov2Trio`).
- `--download`: download MAESTRO v2 if it is not already available locally.

After preparing the Trio subset, run the following commands to transcribe the six Trio wavs and compute metrics with sustain-pedal extension:

```bash
python -m transkun.transcribe maestrov2Trio
python -m transkun.computeMetrics maestrov2Trio --applyPedalExtensionOnEstimated
```

- Input audio: `data/maestrov2Trio/*.wav`
- Estimated MIDI: `result/maestrov2Trio/`
- Ground truth: `data/maestrov2Trio/*.midi` (same stem)
- Metrics: `metric/maestrov2Trio/`

After evaluating PCD-K and MAESTRO v2 Trio, the relevant folders look like this:

```text
data/
├── PCD-K/
│   ├── *_MIX.wav
│   ├── *_MIX_reverb.wav
│   └── *_P.mid
├── maestro-v2.0.0-Trio.csv
└── maestrov2Trio/
    ├── *.wav
    └── *.midi

result/
├── PCD-K/
└── maestrov2Trio/

metric/
├── PCD-K/
└── maestrov2Trio/
```



## Usage with a pretrained model

If you only want to run inference without training, download the released checkpoint and use it for transcription.

### 1) Download the pretrained checkpoint

Weights are not in git. Download this file and save it as `runs/pretrainedTranskunPhase.pt`:

[https://zenodo.org/records/RECORD_ID/files/pretrainedTranskunPhase.pt?download=1](https://zenodo.org/records/RECORD_ID/files/pretrainedTranskunPhase.pt?download=1)

`RECORD_ID` is a placeholder. After the Zenodo upload, replace it in this URL. The matching config is `transkun/pretrained/2.0_phase.conf`.

### 2) Transcribe

Pass a wav file or a folder of wav files, and point `--weightPath` to the downloaded checkpoint. Each wav is written as a MIDI with the same stem. Use `--out` to choose another folder. If `--weightPath` is omitted, the script loads `runs/model.pt`.

```bash
python -m transkun.transcribe /path/to/audio.wav --weightPath runs/pretrainedTranskunPhase.pt
python -m transkun.transcribe /path/to/wav_folder --weightPath runs/pretrainedTranskunPhase.pt
```

If the input audio is not 44.1 kHz, it is resampled internally before transcription.
The named sets `PCD-K` and `maestrov2Trio` work the same way as in the training section.

## License

The code in this repository is released under the [MIT License](LICENSE).

This repository does not redistribute the datasets. MAESTRO v3 is provided by Google under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/?utm_source=chatgpt.com) ([dataset page](https://magenta.withgoogle.com/datasets/maestro?utm_source=chatgpt.com)). The included download script retrieves the dataset directly from its original source. Use of MAESTRO must comply with its license.