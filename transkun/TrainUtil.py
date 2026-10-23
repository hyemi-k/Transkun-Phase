import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_optimizer as optim
import torch.nn as nn
import numpy as np
import copy
from .LayersTransformer import LearnableSpatialPositionEmbedding
from tqdm import tqdm

def torch_load_compat(path, *, map_location=None):
    """
    PyTorch 2.6 changed torch.load default weights_only=True.
    For legacy checkpoints (full pickles), we need weights_only=False.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        # Older PyTorch without weights_only kwarg
        return torch.load(path, map_location=map_location)


class MovingBuffer:

    def __init__(self, initValue = None, maxLen= None):
        from collections import deque
        self.values = deque(maxlen = maxLen)
        if initValue is not None:
            self.step(initValue)
        
    def step(self, value):
        self.values.append(value)

    
    def getQuantile(self, quantile):
        return float(np.quantile(self.values, q = quantile))

def checkNoneGradient(model):
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is None:
            print("Warning: detected parameter with no gradient that requires gradient:")
            print(param)
            print(param.shape)
            print(name)


def average_gradients(model, c = None, parallel = True):
    if parallel:
        size = float(dist.get_world_size())
        if c is None:
            c = size

        checkNoneGradient(model)
        for param in model.parameters():
            if param.requires_grad:
                dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
    else:
        checkNoneGradient(model)
        if c is None:
            c = 1
        for param in model.parameters():
            if param.requires_grad:
                param.grad.data /= c 

def load_state_dict_tolerant(model, state_dict):
    model_dict =model.state_dict()
    # 1. filter out unnecessary keys
    pretrained_dict = {k: v for k, v in state_dict.items() if
                       (k in model_dict) and (model_dict[k].shape == state_dict[k].shape)}
    # 2. overwrite entries in the existing state dict
    model_dict.update(pretrained_dict)
    # 3. load the new state dict
    model.load_state_dict(model_dict)


def save_checkpoint(filename, epoch, nIter, model,  lossTracker, best_state_dict, optimizer, lrScheduler):
    checkpoint = {
            #'conf':model.conf.__dict__,
            'state_dict': model.state_dict(), 
            'best_state_dict': best_state_dict,            
            'epoch':epoch,
            'nIter': nIter,
            'loss_tracker': lossTracker,
            'optimizer_state_dict': optimizer.state_dict(),
            'lr_scheduler_state_dict': lrScheduler.state_dict()
            }
    parent = os.path.dirname(filename)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(checkpoint, filename)

def save_checkpoint_and_best(filename, epoch, nIter, model,  lossTracker, best_state_dict, bestIter, optimizer, lrScheduler):
    checkpoint = {
            #'conf':model.conf.__dict__,
            'state_dict': model.state_dict(),       # last state_dict
            'best_state_dict': best_state_dict,
            'bestIter': bestIter,
            'epoch':epoch,
            'nIter': nIter,
            'loss_tracker': lossTracker,
            'optimizer_state_dict': optimizer.state_dict(),
            'lr_scheduler_state_dict': lrScheduler.state_dict()
            }
    parent = os.path.dirname(filename)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(checkpoint, filename)

def getOptimizerGroup(model):
    param_optimizer = list(model.named_parameters())
    # exclude GroupNorm and PositionEmbedding from weight decay
        # # Parameters with weight decay
        # # Parameters without weight decay
        # {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
    # ]

    noDecay = []
    for name, module in model.named_modules():
        if isinstance(module, nn.GroupNorm) \
                or isinstance(module, nn.LayerNorm) \
                or isinstance(module, LearnableSpatialPositionEmbedding):
            noDecay.extend(list(module.parameters()))
        else:
            noDecay.extend([p for n, p in module.named_parameters() if "bias" in n])
    
    otherParams  =set(model.parameters()) - set(noDecay)
    otherParams = [param for param in model.parameters() if param in otherParams]
    noDecay = set(noDecay)
    noDecay = [param for param in model.parameters() if param in noDecay]


    optimizerConfig = [{"params": otherParams},
                        {"params": noDecay, "weight_decay":0e-7}]

    return optimizerConfig

    
def initializeCheckpoint(Model,
                         device,
                         max_lr,
                         weight_decay,
                         nIter,
                         conf):


    model = Model(conf).to(device)

    optimizerGroup = getOptimizerGroup(model)


    optimizer = optim.AdaBelief(
                            optimizerGroup,
                            max_lr,
                            weight_decouple=True,
                            eps = 1e-8,
                            weight_decay=weight_decay,
                            rectify=True)

    # no warmup

    # warmup original onecycle lr scheduler
    lrScheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr, nIter, pct_start = 0.05, cycle_momentum=False, final_div_factor = 2, div_factor = 20)

    lossTracker = {'train': [], 'val': []}
    best_state_dict = copy.deepcopy(model.state_dict())
    startEpoch = 0 
    startIter = 0

    
    return  startEpoch, startIter, model, lossTracker, best_state_dict, optimizer, lrScheduler
    

def load_checkpoint(
    Model,
    conf,
    filename,
    device,
    strict: bool = False,
    *,
    max_lr: float = 4e-4,
    weight_decay: float = 1e-2,
    nIter: int = 500000,
    reset_lr: bool = False,
    restartFromTheBest: bool = False,
):
    checkpoint = torch_load_compat(filename, map_location=device)

    startEpoch = checkpoint['epoch']
    startIter = checkpoint['nIter']

    
    model = Model(conf = conf).to(device)

    optimizerGroup = getOptimizerGroup(model)
    
    optimizer = optim.AdaBelief(
                            optimizerGroup,
                            max_lr,
                            weight_decouple=True,
                            eps = 1e-8,
                            weight_decay = weight_decay,
                            rectify=True)


    lrScheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr,
        500000,
        pct_start=0.05,
        cycle_momentum=False,
        final_div_factor=2,
        div_factor=20,
    )

    if restartFromTheBest:
        if not strict:
            load_state_dict_tolerant(model, checkpoint['best_state_dict'])
        else:
            model.load_state_dict(checkpoint['best_state_dict'])
        # lrScheduler.load_state_dict( checkpoint['lr_scheduler_state_dict'])
    else:
        if not strict:
            load_state_dict_tolerant(model, checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint['state_dict'])

        if not reset_lr:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            lrScheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])
        else:
            # weights-only load; restart optimizer/scheduler from scratch
            startEpoch = 0
            startIter = 0

    best_state_dict = checkpoint['best_state_dict']

    if reset_lr:
        lossTracker = {'train': [], 'val': []}
        best_state_dict = copy.deepcopy(model.state_dict())
    else:
        lossTracker = checkpoint['loss_tracker']

    return startEpoch, startIter, model, lossTracker, best_state_dict, optimizer, lrScheduler


def computeMetrics(model, x, notes):
    with torch.no_grad():
        logp, _ = model.log_prob(x, notes)
        logp = (logp.sum(-1).mean()).item()

        stats = model.computeStatsMIREVAL(x, notes)

    
    length = x.shape[1]

    nGT = stats["nGT"]
    nEst = stats["nEst"]
    nCorrect = stats["nCorrect"]
    
    result = {
        "logProb": logp,
        "length": length,
        "nGT": nGT,
        "nEst": nEst,
        "nCorrect": nCorrect,
        "noteOffset_precision": stats.get("noteOffset_precision", 0.0),
        "noteOffset_recall": stats.get("noteOffset_recall", 0.0),
        "noteOffset_f1": stats.get("noteOffset_f1", 0.0),
        "pedal64_nGT": stats.get("pedal64_nGT", 0.0),
        "pedal64_nEst": stats.get("pedal64_nEst", 0.0),
        "pedal64_nCorrect": stats.get("pedal64_nCorrect", 0.0),
        "pedal64offset_nGT": stats.get("pedal64offset_nGT", 0.0),
        "pedal64offset_nEst": stats.get("pedal64offset_nEst", 0.0),
        "pedal64offset_nCorrect": stats.get("pedal64offset_nCorrect", 0.0),
        "pedal67_nGT": stats.get("pedal67_nGT", 0.0),
        "pedal67_nEst": stats.get("pedal67_nEst", 0.0),
        "pedal67_nCorrect": stats.get("pedal67_nCorrect", 0.0),
        "pedal67offset_nGT": stats.get("pedal67offset_nGT", 0.0),
        "pedal67offset_nEst": stats.get("pedal67offset_nEst", 0.0),
        "pedal67offset_nCorrect": stats.get("pedal67offset_nCorrect", 0.0),
    }

    return result


def doValidation(model, dataset, parallel, device):

    resultAll = []

    with torch.no_grad():
        for idx, batch in enumerate(tqdm(dataset)):
            notesBatch = [sample["notes"] for sample in batch]
            audioSlices = torch.stack(
                    [torch.from_numpy(sample["audioSlice"]) for sample in batch], dim = 0) . to(device)

            result = computeMetrics(model, audioSlices, notesBatch)
            resultAll.append(result)


    # aggregate the result 
    logPAgg = sum([e["logProb"] for e in resultAll])
    lengthAgg = sum([e["length"]/model.fs for e in resultAll])
    nGT = sum([e["nGT"] for e in resultAll])
    nEst = sum([e["nEst"] for e in resultAll])
    nCorrect= sum([e["nCorrect"] for e in resultAll])
    
    # aggregate note+offset metrics (average across samples)
    noteOffset_precision_avg = sum([e.get("noteOffset_precision", 0.0) for e in resultAll]) / len(resultAll) if len(resultAll) > 0 else 0.0
    noteOffset_recall_avg = sum([e.get("noteOffset_recall", 0.0) for e in resultAll]) / len(resultAll) if len(resultAll) > 0 else 0.0
    noteOffset_f1_avg = sum([e.get("noteOffset_f1", 0.0) for e in resultAll]) / len(resultAll) if len(resultAll) > 0 else 0.0

    pedal64_nGT = sum([e.get("pedal64_nGT", 0.0) for e in resultAll])
    pedal64_nEst = sum([e.get("pedal64_nEst", 0.0) for e in resultAll])
    pedal64_nCorrect = sum([e.get("pedal64_nCorrect", 0.0) for e in resultAll])

    pedal64offset_nGT = sum([e.get("pedal64offset_nGT", 0.0) for e in resultAll])
    pedal64offset_nEst = sum([e.get("pedal64offset_nEst", 0.0) for e in resultAll])
    pedal64offset_nCorrect = sum([e.get("pedal64offset_nCorrect", 0.0) for e in resultAll])

    pedal67_nGT = sum([e.get("pedal67_nGT", 0.0) for e in resultAll])
    pedal67_nEst = sum([e.get("pedal67_nEst", 0.0) for e in resultAll])
    pedal67_nCorrect = sum([e.get("pedal67_nCorrect", 0.0) for e in resultAll])

    pedal67offset_nGT = sum([e.get("pedal67offset_nGT", 0.0) for e in resultAll])
    pedal67offset_nEst = sum([e.get("pedal67offset_nEst", 0.0) for e in resultAll])
    pedal67offset_nCorrect = sum([e.get("pedal67offset_nCorrect", 0.0) for e in resultAll])

    if parallel:
        import torch.distributed as dist

        # note+offset metrics are already averaged per sample, so we need to aggregate them differently
        # For parallel: sum of averages / number of workers (will be averaged again by number of samples)
        noteOffset_precision_sum = sum([e.get("noteOffset_precision", 0.0) for e in resultAll])
        noteOffset_recall_sum = sum([e.get("noteOffset_recall", 0.0) for e in resultAll])
        noteOffset_f1_sum = sum([e.get("noteOffset_f1", 0.0) for e in resultAll])
        
        result = torch.Tensor([
            logPAgg, lengthAgg,
            nGT, nEst, nCorrect,
            noteOffset_precision_sum, noteOffset_recall_sum, noteOffset_f1_sum,
            pedal64_nGT, pedal64_nEst, pedal64_nCorrect,
            pedal64offset_nGT, pedal64offset_nEst, pedal64offset_nCorrect,
            pedal67_nGT, pedal67_nEst, pedal67_nCorrect,
            pedal67offset_nGT, pedal67offset_nEst, pedal67offset_nCorrect,
        ]).cuda()
        dist.all_reduce(result.data)
        logPAgg = float(result[0])
        lengthAgg = float(result[1])
        nGT = float(result[2])
        nEst= float(result[3])
        nCorrect= float(result[4])
        noteOffset_precision_sum = float(result[5])
        noteOffset_recall_sum = float(result[6])
        noteOffset_f1_sum = float(result[7])
        pedal64_nGT = float(result[8])
        pedal64_nEst = float(result[9])
        pedal64_nCorrect = float(result[10])
        pedal64offset_nGT = float(result[11])
        pedal64offset_nEst = float(result[12])
        pedal64offset_nCorrect = float(result[13])
        pedal67_nGT = float(result[14])
        pedal67_nEst = float(result[15])
        pedal67_nCorrect = float(result[16])
        pedal67offset_nGT = float(result[17])
        pedal67offset_nEst = float(result[18])
        pedal67offset_nCorrect = float(result[19])
        
        # Recalculate note+offset averages after parallel reduction
        # Get total number of samples across all workers
        nSamples_total = torch.Tensor([len(resultAll)]).cuda()
        dist.all_reduce(nSamples_total.data)
        nSamples_total = int(nSamples_total.item())
        noteOffset_precision_avg = noteOffset_precision_sum / nSamples_total if nSamples_total > 0 else 0.0
        noteOffset_recall_avg = noteOffset_recall_sum / nSamples_total if nSamples_total > 0 else 0.0
        noteOffset_f1_avg = noteOffset_f1_sum / nSamples_total if nSamples_total > 0 else 0.0

     
    meanNLLPerSecond = -logPAgg/lengthAgg if lengthAgg > 0 else 0.0
    note_precision = nCorrect/nEst if nEst > 0 else 0.0
    note_recall = nCorrect/nGT if nGT > 0 else 0.0
    if note_precision + note_recall > 0:
        note_f1 = 2 * note_precision * note_recall / (note_precision + note_recall)
    else:
        note_f1 = 0.0

    pedal64_precision = pedal64_nCorrect / pedal64_nEst if pedal64_nEst > 0 else 0.0
    pedal64_recall = pedal64_nCorrect / pedal64_nGT if pedal64_nGT > 0 else 0.0
    pedal64_f1 = (2 * pedal64_precision * pedal64_recall / (pedal64_precision + pedal64_recall)) if (pedal64_precision + pedal64_recall) > 0 else 0.0

    pedal64offset_precision = pedal64offset_nCorrect / pedal64offset_nEst if pedal64offset_nEst > 0 else 0.0
    pedal64offset_recall = pedal64offset_nCorrect / pedal64offset_nGT if pedal64offset_nGT > 0 else 0.0
    pedal64offset_f1 = (2 * pedal64offset_precision * pedal64offset_recall / (pedal64offset_precision + pedal64offset_recall)) if (pedal64offset_precision + pedal64offset_recall) > 0 else 0.0

    # pedal67 metrics calculated but not included in output


    return {
        "meanNLL": meanNLLPerSecond,
        "note_precision": note_precision,
        "note_recall": note_recall,
        "note_f1": note_f1,
        "noteOffset_precision": noteOffset_precision_avg,
        "noteOffset_recall": noteOffset_recall_avg,
        "noteOffset_f1": noteOffset_f1_avg,
        "pedal64_precision": pedal64_precision,
        "pedal64_recall": pedal64_recall,
        "pedal64_f1": pedal64_f1,
        "pedal64offset_precision": pedal64offset_precision,
        "pedal64offset_recall": pedal64offset_recall,
        "pedal64offset_f1": pedal64offset_f1,
        # "pedal64_nGT": pedal64_nGT,
        # "pedal64_nEst": pedal64_nEst,
        # "pedal64offset_nGT": pedal64offset_nGT,
        # "pedal64offset_nEst": pedal64offset_nEst,
    }


