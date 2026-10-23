import argparse
import collections
import os
import pathlib
import warnings
from multiprocessing import Pool

import numpy as np
import scipy
import tqdm

from . import Data
from . import Evaluation


def repo_root():
    return pathlib.Path(__file__).resolve().parent.parent


def dataset_gt_root(dataset):
    if dataset == "PCD-K":
        return repo_root() / "data" / "PCD-K"
    return pathlib.Path(f"../{dataset}/midi_only")


def dataset_est_root(dataset, snr):
    root = pathlib.Path(f"./result_{dataset}")
    return root / snr if snr else root


def dataset_metric_root(dataset, snr):
    root = pathlib.Path(f"metric_{dataset}")
    return root / snr if snr else root


def dataset_snrs(dataset):
    if dataset == "PCD-K":
        return [""]
    return ["snr0dB"]


def resolve_gt_midi(gt_root, est_path, dataset):
    name = est_path.name
    candidates = [gt_root / name]
    if dataset == "PCD-K":
        for suffix in ("_MIX_reverb.mid", "_MIX_reverb.midi", "_MIX.mid", "_MIX.midi"):
            if name.endswith(suffix):
                stem = name[: -len(suffix)]
                candidates = [
                    gt_root / f"{stem}_P.mid",
                    gt_root / f"{stem}_P.midi",
                    *candidates,
                ]
                break
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def eval(args):
    path, estPath, gtPath, extendSustainPedal, computeDeviations, pedalOffset, alignOnset, dither, extendPedalEst, onsetTolerance, dataset = args

    audioName = str(path.relative_to(estPath))
    targetPath = resolve_gt_midi(gtPath, path, dataset)

    notesEst = Data.parseMIDIFile(str(path), extendSustainPedal=extendPedalEst)
    notesGT = Data.parseMIDIFile(
        str(targetPath),
        extendSustainPedal=extendSustainPedal,
        pedal_ext_offset=pedalOffset,
    )
    metrics = Evaluation.compareTranscription(
        notesEst,
        notesGT,
        splitPedal=True,
        computeDeviations=computeDeviations,
        onset_tolerance=onsetTolerance,
    )
    return metrics, audioName


PRF_NAMES = ("P", "R", "F1", "Overlap")

METRIC_ROWS = (
    ("frame", "Frame"),
    ("note", "Note (onset)"),
    ("note+offset", "Note + offset"),
    ("note+velocity+offset", "Note + offset + velocity"),
    ("pedal64frame", "Sustain pedal frame (CC64)"),
    ("pedal64", "Sustain pedal event (CC64)"),
)


def format_prf(value):
    parts = []
    for i, v in enumerate(value):
        name = PRF_NAMES[i] if i < len(PRF_NAMES) else f"v{i}"
        parts.append(f"{name}={v:.4f}")
    if len(value) >= 3:
        parts.append(f"F1%={value[2] * 100:.1f}")
    return "  ".join(parts)


def write_metric_block(f_txt, title, key_prefix, resultAgg):
    if key_prefix not in resultAgg:
        return
    f_txt.write(f"{title}:\n")
    f_txt.write(f"  {format_prf(resultAgg[key_prefix])}\n")


def print_metrics_summary(resultAgg, n_files, estPath, gtPath):
    print()
    print("=" * 78)
    print(f"Transcription metrics  files={n_files}")
    print(f"  estimated : {estPath}")
    print(f"  ground truth: {gtPath}")
    print("  P/R/F1/Overlap = precision / recall / F1 / average overlap")
    print("-" * 78)
    if "nGT" in resultAgg or "nEst" in resultAgg:
        print(
            "  notes (mean/file): GT={:.2f}  Est={:.2f}".format(
                float(resultAgg.get("nGT", 0.0)),
                float(resultAgg.get("nEst", 0.0)),
            )
        )
        print("-" * 78)
    for key, title in METRIC_ROWS:
        if key not in resultAgg:
            continue
        print(f"{title:40s} {format_prf(resultAgg[key])}")
    if "deviation_onset_normality" in resultAgg or "deviation_offset_normality" in resultAgg:
        print("-" * 78)
        print(
            "Anderson-Darling (lower ≈ more normal): onset={:.4f}  offset={:.4f}".format(
                float(resultAgg.get("deviation_onset_normality", 0.0)),
                float(resultAgg.get("deviation_offset_normality", 0.0)),
            )
        )
    print("=" * 78)


def main():
    argParser = argparse.ArgumentParser(
        description=(
            "Compute transcription metrics from estimated MIDI files.\n"
            "Estimated MIDIs are matched to ground-truth MIDIs by filename.\n"
            "Each score is reported as precision (P), recall (R), F1, and overlap."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    argParser.add_argument("dataset", help="Dataset name, e.g. PCD-K or maestrov2Trio")
    argParser.add_argument("--outputJSON", help="Optional path for detailed per-file metrics")
    argParser.add_argument(
        "--noPedalExtension",
        action="store_true",
        help="Do not extend ground-truth notes by sustain pedal",
    )
    argParser.add_argument(
        "--applyPedalExtensionOnEstimated",
        action="store_true",
        help="Extend estimated notes by sustain pedal",
    )
    argParser.add_argument("--nProcess", nargs="?", type=int, default=1, help="Number of workers")
    argParser.add_argument("--alignOnset", action="store_true", help="Realign onsets (unused)")
    argParser.add_argument("--dither", default=0.0, type=float, help="Dither amount (unused)")
    argParser.add_argument(
        "--pedalOffset",
        default=0.0,
        type=float,
        help="Offset added to ground-truth sustain pedal when extending notes",
    )
    argParser.add_argument("--onsetTolerance", default=0.05, type=float)

    warnings.filterwarnings("ignore", module="mir_eval")
    args = argParser.parse_args()

    dataset = args.dataset
    snrs = dataset_snrs(dataset)

    if not (("PCDD" in dataset) or ("MAESTROv2" in dataset) or dataset == "PCD-K"):
        raise ValueError(f"Dataset {dataset} not supported")

    gtPathObj = dataset_gt_root(dataset)
    if not gtPathObj.is_dir():
        raise FileNotFoundError(f"Ground-truth MIDI folder not found: {gtPathObj}")

    for snr in snrs:
            if snr:
                print(f"SNR: {snr}")
            estPath = dataset_est_root(dataset, snr)
            metricDir = dataset_metric_root(dataset, snr)
            outputJSON = str(metricDir / "metrics.txt")
            outputJSONtotal = str(metricDir / "total_performance.txt")
            outputJSONtotal_pedal = str(metricDir / "total_performance_pedal.txt")

            extendPedal = not args.noPedalExtension
            extendPedalEst = args.applyPedalExtensionOnEstimated
            computeDeviations = True
            nProcess = args.nProcess
            pedalOffset = args.pedalOffset
            alignOnset = args.alignOnset
            dither = args.dither
            onsetTolerance = args.onsetTolerance

            if not estPath.is_dir():
                raise FileNotFoundError(f"Estimated MIDI folder not found: {estPath}")

            filenames = list(estPath.glob(os.path.join("**", "*.midi"))) + list(
                estPath.glob(os.path.join("**", "*.mid"))
            )
            print(f"Found {len(filenames)} estimated MIDI files in {estPath}")

            filenamesFiltered = []
            for filename in filenames:
                targetPath = resolve_gt_midi(gtPathObj, filename, dataset)
                if targetPath.exists():
                    filenamesFiltered.append(filename)
                else:
                    print(targetPath, filename)
                    raise ValueError(f"Missing ground-truth MIDI for {filename.name}")
            if not filenamesFiltered:
                raise FileNotFoundError(f"No estimated MIDI files found in {estPath}")
            print(f"Matched {len(filenamesFiltered)} files to ground-truth MIDI in {gtPathObj}")

            eval_args = [
                (
                    _,
                    estPath,
                    gtPathObj,
                    extendPedal,
                    computeDeviations,
                    pedalOffset,
                    alignOnset,
                    dither,
                    extendPedalEst,
                    onsetTolerance,
                    dataset,
                )
                for _ in filenamesFiltered
            ]

            if nProcess > 1:
                with Pool(nProcess) as p:
                    metricsAll = list(
                        tqdm.tqdm(p.imap_unordered(eval, eval_args), total=len(filenamesFiltered))
                    )
            else:
                metricsAll = list(tqdm.tqdm(map(eval, eval_args), total=len(filenamesFiltered)))

            aggDict = collections.defaultdict(list)
            for m, _ in metricsAll:
                for key in m:
                    aggDict[key].append(m[key])

            resultAgg = dict()
            for key in aggDict:
                if key == "deviations":
                    devAll = sum(aggDict[key], [])
                    dev_onset = np.array([_[1] for _ in devAll])
                    dev_offset = np.array([_[2] for _ in devAll])
                    resultAgg["deviation_onset_normality"] = scipy.stats.anderson(dev_onset).statistic
                    resultAgg["deviation_offset_normality"] = scipy.stats.anderson(dev_offset).statistic
                else:
                    tmp = np.array(aggDict[key])
                    resultAgg[key] = np.mean(tmp, axis=0).tolist()

            print_metrics_summary(resultAgg, len(filenamesFiltered), estPath, gtPathObj)

            keys_for_final = ["frame", "note", "note+offset", "note+velocity+offset"]
            keys_for_final_pedal = ["pedal64frame", "pedal64", "pedal64+offset"]

            txt_path = pathlib.Path(outputJSON)
            os.makedirs(os.path.dirname(str(txt_path)), exist_ok=True)
            with open(txt_path, "w") as f_txt:
                f_txt.write(f"{estPath}\n")
                f_txt.write(f"ground truth: {gtPathObj}\n")
                f_txt.write("P/R/F1/Overlap = precision / recall / F1 / average overlap\n")
                f_txt.write(
                    "notes (mean/file): GT={:.2f}  Est={:.2f}\n".format(
                        float(resultAgg.get("nGT", 0.0)),
                        float(resultAgg.get("nEst", 0.0)),
                    )
                )
                f_txt.write("===========================\n\n")

                write_metric_block(f_txt, "Frame-level", "frame", resultAgg)
                write_metric_block(f_txt, "Note-level", "note", resultAgg)
                write_metric_block(f_txt, "Note with offset", "note+offset", resultAgg)
                write_metric_block(f_txt, "Note with offset + velocity", "note+velocity+offset", resultAgg)
                write_metric_block(f_txt, "Sustain Pedal Frame-level", "pedal64frame", resultAgg)
                write_metric_block(f_txt, "Sustain Pedal Note-level", "pedal64", resultAgg)

                if "deviation_onset_normality" in resultAgg:
                    f_txt.write(
                        "Deviation Onset Normality Statistic: {:.4f}\n".format(
                            resultAgg["deviation_onset_normality"]
                        )
                    )
                if "deviation_offset_normality" in resultAgg:
                    f_txt.write(
                        "Deviation Offset Normality Statistic: {:.4f}\n".format(
                            resultAgg["deviation_offset_normality"]
                        )
                    )

                for m, path in metricsAll:
                    f_txt.write(f'{path} : {m["note"][2] * 100:.1f}\n')

                final_line = []
                for key in keys_for_final:
                    final_line.extend(resultAgg.get(key, [])[:3])
                f_txt.write("\n")
                f_txt.write("\t".join([f"{v:.4f}" for v in final_line]))
                f_txt.write("\n")

            with open(outputJSONtotal, "a+") as f_total:
                final_line = []
                for key in keys_for_final:
                    final_line.extend(resultAgg.get(key, [])[:3])
                f_total.write(f"{estPath}\t")
                f_total.write("\t".join([f"{v:.4f}" for v in final_line]))
                f_total.write("\n")

            with open(outputJSONtotal_pedal, "a+") as f_total_pedal:
                final_line = []
                for key in keys_for_final_pedal:
                    final_line.extend(resultAgg.get(key, [])[:3])
                f_total_pedal.write(f"{estPath}\t")
                f_total_pedal.write("\t".join([f"{v:.4f}" for v in final_line]))
                f_total_pedal.write("\n")


if __name__ == "__main__":
    main()
