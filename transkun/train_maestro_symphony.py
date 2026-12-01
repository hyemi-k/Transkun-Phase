import os
import random
import copy
import time
import math
import argparse

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import moduleconf

from . import Data
from .TrainUtil import (
    MovingBuffer,
    average_gradients,
    doValidation,
    initializeCheckpoint,
    load_checkpoint,
    save_checkpoint,
    save_checkpoint_and_best,
)


def train(workerId, nWorker, filename, runSeed, args):
    parallel = nWorker > 1
    if parallel:
        os.environ["MASTER_ADDR"] = args.master_addr
        os.environ["MASTER_PORT"] = args.master_port
        dist.init_process_group("nccl", rank=workerId, world_size=nWorker)

    device = torch.device(
        "cuda:" + str(workerId % torch.cuda.device_count())
        if torch.cuda.is_available()
        else "cpu"
    )
    torch.cuda.set_device(device)

    random.seed(runSeed + workerId)
    np.random.seed(runSeed + workerId)
    torch.manual_seed(runSeed + workerId)
    torch.cuda.manual_seed(runSeed + workerId)

    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    confManager = moduleconf.parseFromFile(args.modelConf)
    TranskunPhase = confManager["Model"].module.TranskunPhase
    conf = confManager["Model"].config
    print(f"lambda: {conf.onsetPriorLambda}, lr: {args.max_lr}, nIter: {args.nIter}")

    if workerId == 0 and not os.path.exists(filename):
        print("initializing the model...")
        startEpoch, startIter, model, lossTracker, best_state_dict, optimizer, lrScheduler = (
            initializeCheckpoint(
                TranskunPhase,
                device=device,
                max_lr=args.max_lr,
                weight_decay=args.weight_decay,
                nIter=args.nIter,
                conf=conf,
            )
        )
        save_checkpoint(
            filename, startEpoch, startIter, model, lossTracker, best_state_dict, optimizer, lrScheduler
        )

    if parallel:
        dist.barrier()

    startEpoch, startIter, model, lossTracker, best_state_dict, optimizer, lrScheduler = load_checkpoint(
        TranskunPhase, conf, filename, device
    )
    bestIter = -1
    print("#{} loaded".format(workerId))
    model.collectOnsetStats = True

    if workerId == 0:
        writer = SummaryWriter(filename + ".log")

    globalStep = startIter
    batchSize = args.batchSize
    hopSize = conf.segmentHopSizeInSecond if args.hopSize is None else args.hopSize
    chunkSize = conf.segmentSizeInSecond if args.chunkSize is None else args.chunkSize
    gradNormHist = MovingBuffer(initValue=40, maxLen=10000)

    augmentator = None
    if args.augment:
        augmentator = Data.AugmentatorAudiomentations(
            sampleRate=44100, noiseFolder=args.noiseFolder, convIRFolder=args.irFolder
        )

    print("startEpoch: ", startEpoch)
    startEpoch = 0
    for epoc in range(startEpoch, 1):
        dataIter = Data.DatasetMaestroVnIterator(
            hopSize,
            chunkSize,
            seed=epoc * 100 + runSeed,
            augmentator=augmentator,
            notesStrictlyContained=False,
            maestroPath=args.datasetPath,
            symphonyPath=args.symphonyPath,
            cachePath=args.cachePath,
            split="train",
        )
        datavalIter = Data.DatasetMaestroVnValidationSetLoadIterator(
            hopSize,
            chunkSize,
            seed=epoc * 100 + runSeed,
            augmentator=None,
            notesStrictlyContained=False,
            maestroPath=args.datasetPath,
            symphonyPath=args.symphonyPath,
            cachePath=args.cachePath,
            split="validation",
        )

        if parallel:
            sampler = torch.utils.data.distributed.DistributedSampler(dataIter)
            sampler.set_epoch(epoc)
            dataloader = torch.utils.data.DataLoader(
                dataIter,
                batch_size=batchSize,
                collate_fn=Data.collate_fn_batching,
                num_workers=args.dataLoaderWorkers,
                sampler=sampler,
                drop_last=True,
                prefetch_factor=max(4, args.dataLoaderWorkers),
                persistent_workers=args.dataLoaderWorkers > 0,
            )
        else:
            shuffle_gen = torch.Generator()
            shuffle_gen.manual_seed(epoc * 1000000 + startIter)
            dataloader = torch.utils.data.DataLoader(
                dataIter,
                batch_size=batchSize,
                collate_fn=Data.collate_fn_batching,
                num_workers=args.dataLoaderWorkers,
                shuffle=True,
                generator=shuffle_gen,
                drop_last=True,
                prefetch_factor=max(4, args.dataLoaderWorkers),
                persistent_workers=args.dataLoaderWorkers > 0,
            )

        dataloader_iter = iter(dataloader)
        lossAll = []
        globalStepWarmupCutoff = globalStep + 0

        for idx in tqdm(
            range(startIter, args.nIter),
            initial=startIter,
            total=args.nIter,
        ):
            if idx != startIter and idx % 10000 == 9999:
                dataloader_iter = iter(dataloader)
                if parallel:
                    sampler.set_epoch(epoc * 1000000 + idx)
                else:
                    shuffle_gen.manual_seed(epoc * 1000000 + idx)

            try:
                batch = next(dataloader_iter)
            except StopIteration:
                dataloader_iter = iter(dataloader)
                batch = next(dataloader_iter)

            globalStep = idx

            if workerId == 0:
                currentLR = [p["lr"] for p in optimizer.param_groups][0]
                writer.add_scalar("Optimizer/lr", currentLR, globalStep)

            computeStats = idx % 40 == 0

            model.train()
            optimizer.zero_grad()

            totalBatch = torch.zeros(1).cuda()
            totalLoss = torch.zeros(1).cuda()
            totalLen = torch.zeros(1).cuda()
            totalGT = torch.zeros(1).cuda()
            totalEst = torch.zeros(1).cuda()
            totalCorrect = torch.zeros(1).cuda()
            totalGTFramewise = torch.zeros(1).cuda()
            totalEstFramewise = torch.zeros(1).cuda()
            totalCorrectFramewise = torch.zeros(1).cuda()
            totalSEVelocity = torch.zeros(1).cuda()
            totalSEOF = torch.zeros(1).cuda()

            notesBatch = batch["notes"]
            audioSlices = batch["audioSlices"].to(device)
            audioLength = audioSlices.shape[1] / model.conf.fs

            log_prob_out = model.log_prob(audioSlices, notesBatch)
            if isinstance(log_prob_out, (list, tuple)) and len(log_prob_out) >= 2:
                logp, onsetBCE = log_prob_out[0], log_prob_out[1]
            else:
                raise RuntimeError(
                    "Unexpected return value from model.log_prob(): expected tuple/list with at least 2 elements."
                )

            loss = (-logp.sum(-1).mean()) + model.onsetLossWeight * onsetBCE.mean()
            (loss / 50).backward()

            totalBatch = totalBatch + 1
            totalLen = totalLen + audioLength
            totalLoss = totalLoss + loss.detach().float()

            if computeStats:
                with torch.no_grad():
                    model.eval()
                    stats = model.computeStats(audioSlices, notesBatch)
                    stats2 = model.computeStatsMIREVAL(audioSlices, notesBatch)
                totalGT = totalGT + stats2["nGT"]
                totalEst = totalEst + stats2["nEst"]
                totalCorrect = totalCorrect + stats2["nCorrect"]
                totalGTFramewise = totalGTFramewise + stats["nGTFramewise"]
                totalEstFramewise = totalEstFramewise + stats["nEstFramewise"]
                totalCorrectFramewise = totalCorrectFramewise + stats["nCorrectFramewise"]
                totalSEVelocity = totalSEVelocity + stats["seVelocityForced"]
                totalSEOF = totalSEOF + stats["seOFForced"]

            if parallel:
                dist.all_reduce(totalLoss.data)
                dist.all_reduce(totalLen.data)
                dist.all_reduce(totalBatch.data)
                if computeStats:
                    dist.all_reduce(totalGT.data)
                    dist.all_reduce(totalEst.data)
                    dist.all_reduce(totalCorrect.data)
                    dist.all_reduce(totalGTFramewise.data)
                    dist.all_reduce(totalEstFramewise.data)
                    dist.all_reduce(totalCorrectFramewise.data)
                    dist.all_reduce(totalSEOF.data)
                    dist.all_reduce(totalSEVelocity.data)
                average_gradients(model, totalLen, parallel)

            loss = totalLoss / totalLen
            curClipValue = gradNormHist.getQuantile(args.gradClippingQuantile)
            totalNorm = torch.nn.utils.clip_grad_norm_(model.parameters(), curClipValue)
            gradNormHist.step(totalNorm.item())
            optimizer.step()

            try:
                if globalStep > globalStepWarmupCutoff:
                    lrScheduler.step()
            except Exception:
                pass

            if workerId == 0:
                writer.add_scalar("Loss/train", loss.item(), globalStep)
                writer.add_scalar("Optimizer/gradNorm", totalNorm.item(), globalStep)
                writer.add_scalar("Optimizer/clipValue", curClipValue, globalStep)

                if computeStats:
                    nGT = totalGT.item() + 1e-4
                    nEst = totalEst.item() + 1e-4
                    nCorrect = totalCorrect.item() + 1e-4
                    precision = nCorrect / nEst
                    recall = nCorrect / nGT
                    f1 = 2 * precision * recall / (precision + recall)

                    writer.add_scalar("Loss/train_note_f1", f1, globalStep)
                    writer.add_scalar("Loss/train_note_precision", precision, globalStep)
                    writer.add_scalar("Loss/train_note_recall", recall, globalStep)

                    nGTFramewise = totalGTFramewise.item() + 1e-4
                    nEstFramewise = totalEstFramewise.item() + 1e-4
                    nCorrectFramewise = totalCorrectFramewise.item() + 1e-4
                    precisionFrame = nCorrectFramewise / nEstFramewise
                    recallFrame = nCorrectFramewise / nGTFramewise
                    f1Frame = 2 * precisionFrame * recallFrame / (precisionFrame + recallFrame)
                    mseVelocity = totalSEVelocity.item() / nGT
                    mseOF = totalSEOF.item() / nGT

                    writer.add_scalar("Loss/train_f1_frame", f1Frame, globalStep)
                    writer.add_scalar("Loss/train_precision_frame", precisionFrame, globalStep)
                    writer.add_scalar("Loss/train_recall_frame", recallFrame, globalStep)
                    writer.add_scalar("Loss/train_mse_velocity", mseVelocity, globalStep)
                    writer.add_scalar("Loss/train_mse_OF", mseOF, globalStep)
                    if model.lastOnsetStats is not None:
                        for k, v in model.lastOnsetStats.items():
                            writer.add_scalar(f"OnsetStats/{k}", v, globalStep)

                if math.isnan(loss.item()):
                    exit()
                lossAll.append(loss.item())

                if globalStep % 2000 == 1999:
                    dataIterVal = datavalIter
                    if parallel:
                        samplerVal = torch.utils.data.distributed.DistributedSampler(dataIterVal)
                        dataloaderVal = torch.utils.data.DataLoader(
                            dataIterVal,
                            batch_size=batchSize,
                            collate_fn=Data.collate_fn,
                            num_workers=args.dataLoaderWorkers,
                            sampler=samplerVal,
                        )
                    else:
                        dataloaderVal = torch.utils.data.DataLoader(
                            dataIterVal,
                            batch_size=batchSize,
                            collate_fn=Data.collate_fn,
                            num_workers=args.dataLoaderWorkers,
                            shuffle=True,
                        )

                    model.eval()
                    valResult = doValidation(model, dataloaderVal, parallel=parallel, device=device)
                    f1 = valResult["note_f1"]

                    lossAveraged = sum(lossAll) / len(lossAll)
                    lossAll = []
                    lossTracker["train"].append(lossAveraged)
                    lossTracker["val"].append(f1)

                    for key in valResult:
                        writer.add_scalar("val/" + key, valResult[key], globalStep)

                    if f1 >= max(lossTracker["val"]) * 1.00:
                        #print(f"best updated at {globalStep + 1} iteration")
                        best_state_dict = copy.deepcopy(model.state_dict())
                        bestIter = globalStep + 1

                    save_checkpoint_and_best(
                        filename,
                        0,
                        globalStep + 1,
                        model,
                        lossTracker,
                        best_state_dict,
                        bestIter,
                        optimizer,
                        lrScheduler,
                    )

                # if globalStep % 300000 == 299999:
                #     save_checkpoint_and_best(
                #         filename.replace(".pt", "_300K.pt"),
                #         0,
                #         globalStep + 1,
                #         model,
                #         lossTracker,
                #         best_state_dict,
                #         bestIter,
                #         optimizer,
                #         lrScheduler,
                #     )

            if workerId != 0 and globalStep % 2000 == 1999:
                dataIterVal = datavalIter
                if parallel:
                    samplerVal = torch.utils.data.distributed.DistributedSampler(dataIterVal)
                    dataloaderVal = torch.utils.data.DataLoader(
                        dataIterVal,
                        batch_size=batchSize,
                        collate_fn=Data.collate_fn,
                        num_workers=args.dataLoaderWorkers,
                        sampler=samplerVal,
                    )
                else:
                    dataloaderVal = torch.utils.data.DataLoader(
                        dataIterVal,
                        batch_size=batchSize,
                        collate_fn=Data.collate_fn,
                        num_workers=args.dataLoaderWorkers,
                        shuffle=True,
                    )
                model.eval()
                doValidation(model, dataloaderVal, parallel=parallel, device=device)

            globalStep += 1

    print(filename, bestIter)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Perform Training")
    parser.add_argument("saved_filename", nargs="?", default="runs/model.pt")
    parser.add_argument("--nProcess", help="# of processes for parallel training", default=1, type=int)
    parser.add_argument("--master_addr", help="master address for distributed training", default="127.0.0.1")
    parser.add_argument("--master_port", help="master port number for distributed training", default="29500")
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument(
        "--datasetPath",
        default=Data.DEFAULT_MAESTRO_PATH,
        help="MAESTRO v3 root from download_data.py (data/maestro-v3.0.0)",
    )
    parser.add_argument("--datasetMetaFile_train", required=False)
    parser.add_argument("--datasetMetaFile_val", required=False)
    parser.add_argument(
        "--symphonyPath",
        default=Data.DEFAULT_SYMPHONY_AUDIO_PATH,
        help="Symphony wav directory from download_data.py (data/symphony/audio)",
    )
    parser.add_argument(
        "--cachePath",
        default=Data.DEFAULT_CACHE_PATH,
        help="Directory for MAESTRO MIDI annotation pickles (not split audio)",
    )
    parser.add_argument("--batchSize", default=8, type=int)
    parser.add_argument("--hopSize", required=False, type=float)
    parser.add_argument("--chunkSize", required=False, type=float)
    parser.add_argument("--dataLoaderWorkers", default=2, type=int)
    parser.add_argument("--gradClippingQuantile", default=0.8, type=float)
    parser.add_argument("--max_lr", default=4e-4, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--nIter", default=500000, type=int)
    parser.add_argument(
        "--modelConf",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretrained", "2.0_phase.conf"),
        help="path to the model conf file (default: transkun/pretrained/2.0_phase.conf)",
    )
    parser.add_argument("--augment", action="store_true", help="enable data augmentation")
    parser.add_argument("--noiseFolder", required=False)
    parser.add_argument("--irFolder", required=False)

    args = parser.parse_args()
    num_processes = args.nProcess
    saved_filename = args.saved_filename
    runSeed = 42
    print(f"runSeed: {runSeed}")

    mp.set_start_method("spawn", force=True)
    if num_processes == 1:
        train(0, 1, saved_filename, runSeed, args)
    else:
        mp.spawn(
            fn=train,
            args=(num_processes, saved_filename, runSeed, args),
            nprocs=num_processes,
            join=True,
            daemon=False,
        )
