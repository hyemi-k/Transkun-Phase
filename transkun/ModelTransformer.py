import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.utils.checkpoint
import math
from .Data import *
from .Util import *
import torch.distributed as dist
from .Evaluation import *
from .LayersTransformer import *
from collections import defaultdict


from . import CRF


class ModelConfig:
    def __init__(self):

        self.f_min = 30
        self.f_max = 8000
        self.n_mels = 229

        self.segmentHopSizeInSecond = 8
        self.segmentSizeInSecond = 16

        self.hopSize = 1024
        self.windowSize = 4096
        self.fs = 44100
        self.nExtraWins = 5

        self.baseSize = 40
        self.downsampleF = True

        self.posEmbedInitGamma = 1

        self.nHead = 4
        self.fourierSize = 64

        self.nLayers = 6
        self.enabledAttn =["F", "T"]
        self.hiddenFactorAttn= 1
        self.hiddenFactor = 4

        self.velocityPredictorHiddenSize = 512
        self.refinedOFPredictorHiddenSize = 512

        self.scoringExpansionFactor = 4
        self.useInnerProductScorer = True


        self.scoreDropoutProb = 0.1
        self.contextDropoutProb = 0.1
        self.velocityDropoutProb = 0.1
        self.refinedOFDropoutProb= 0.1

        # onset prior/loss config (added for phase-based onset head)
        self.onsetPhaseMagPower = 1.0
        self.onsetPriorLambda = 1.0
        self.onsetPriorEps = 1e-4
        self.onsetLossWeight = 1.0

    def __repr__(self):
        return repr(self.__dict__)

Config = ModelConfig



class TranskunPhase(torch.nn.Module):
    Config = ModelConfig
    def __init__(self, conf):
        super().__init__()

        self.conf = conf
        self.hopSize = conf.hopSize

        self.windowSize = conf.windowSize
        self.fs = conf.fs

        self.segmentSizeInSecond = conf.segmentSizeInSecond
        self.segmentHopSizeInSecond = conf.segmentHopSizeInSecond


        self.framewiseFeatureExtractor = MelSpectrum(conf.windowSize,
                                                     f_min = conf.f_min,
                                                     f_max = conf.f_max,
                                                     n_mels = conf.n_mels,
                                                     fs = conf.fs,
                                                     nExtraWins = conf.nExtraWins,
                                                     log=True,
                                                     toMono=True
                                                     )

        self.targetMIDIPitch= [-64, -67] + list(range(21, 108+1))
        
        
        self.nPedals = 2
        self.nKeys = 88

        # onset head path (phase-based saliency)
        self.onsetPhaseMagPower = conf.onsetPhaseMagPower
        self.onsetPriorLambda = conf.onsetPriorLambda               
        self.onsetPriorEps = conf.onsetPriorEps
        self.onsetLossWeight = conf.onsetLossWeight
        self.onsetSpectrogram = Spectrum(conf.windowSize, nExtraWins = 0, log = False)
        self.onsetFreqBins = conf.windowSize//2 + 1
        self.onsetHead = nn.Sequential(
                                nn.LayerNorm(self.onsetFreqBins),
                                nn.Linear(self.onsetFreqBins, 256),
                                nn.GELU(),                                
                                nn.Linear(256, self.nKeys)
                                )
        self.ctxDim = conf.baseSize*conf.scoringExpansionFactor
        self.collectOnsetStats = False
        self.lastOnsetStats = None

        useInnerProductScorer = conf.useInnerProductScorer
        self.useInnerProductScorer = useInnerProductScorer
        if useInnerProductScorer:
            self.scorer = ScaledInnerProductIntervalScorer(
                    conf.baseSize*conf.scoringExpansionFactor,
                    1,
                    dropoutProb = conf.scoreDropoutProb)
        else:
            from .Layers_ablation import PairwiseFeatureBatch
            self.scorerProj = nn.Linear(len(self.targetMIDIPitch)*conf.baseSize, 512)
            self.scorer = PairwiseFeatureBatch(512, outputSize= len(self.targetMIDIPitch) )


        self.velocityPredictor = nn.Sequential(
                                nn.Linear(conf.baseSize*3*conf.scoringExpansionFactor,
                                    conf.velocityPredictorHiddenSize),
                                nn.GELU(),
                                nn.Dropout(conf.velocityDropoutProb),
                                nn.Linear(conf.velocityPredictorHiddenSize, 128)
                                )


        # output dequantize offset + presence logits
        self.refinedOFPredictor = nn.Sequential(
                                nn.Linear(conf.baseSize*3*conf.scoringExpansionFactor,
                                    conf.refinedOFPredictorHiddenSize),
                                nn.GELU(),
                                nn.Dropout(conf.refinedOFDropoutProb),
                                nn.Linear(conf.refinedOFPredictorHiddenSize, 4)
                                )

        
        self.backbone = Backbone(
                            inputSize = self.framewiseFeatureExtractor.nChannel,
                            baseSize = conf.baseSize,
                            posEmbedInitGamma = conf.posEmbedInitGamma,
                            nHead = conf.nHead,
                            fourierSize = conf.fourierSize,
                            hiddenFactor = conf.hiddenFactor,
                            hiddenFactorAttn = conf.hiddenFactorAttn,
                            expansionFactor = conf.scoringExpansionFactor,
                            nLayers = conf.nLayers,
                            dropoutProb = conf.contextDropoutProb,
                            enabledAttn =conf.enabledAttn,
                            downsampleF = conf.downsampleF)
        
        
    def getDevice(self):
        return next(self.parameters()).device

                
    def processFramesBatch(self, framesBatch):
        
        nBatch = framesBatch.shape[0]
        
        # gain normalization
        framesBatchMean = torch.mean(framesBatch, dim = [1,2,3], keepdim=True)
        framesBatchStd = torch.std(framesBatch, dim = [1,2,3], keepdim=True)
        framesBatch = (framesBatch - framesBatchMean)/(framesBatchStd+ 1e-8)

        # added onset saliency branch
        onsetSaliency = self.computeOnsetSaliency(framesBatch)
        onsetLogits = self.onsetHead(onsetSaliency)

        featuresBatch = self.framewiseFeatureExtractor(framesBatch).contiguous()


        # now with shape [nBatch, nAudioChannel, nStep, NFreq, nChannel]
        nChannel = 1


        featuresBatch  = featuresBatch.view(nBatch*nChannel, *featuresBatch.shape[-3:])
        # now with shape [nBatch* nAudioChannel, nStep, NFreq, nChannel]


        ctx = self.backbone(featuresBatch, outputIndices = torch.tensor(self.targetMIDIPitch, device = featuresBatch.device))

        if onsetLogits.shape[1] != ctx.shape[-2]:
            if onsetLogits.shape[1] < ctx.shape[-2]:
                padT = ctx.shape[-2] - onsetLogits.shape[1]
                onsetLogits = F.pad(onsetLogits, (0, 0, 0, padT))
            else:
                onsetLogits = onsetLogits[:, :ctx.shape[-2]]

    
        if self.useInnerProductScorer:
            S_batch, S_skip_batch = self.scorer(ctx)
            # now with shape [ nStep, nStep, nBatch, nSym ] 
        else:
            ctxScore = ctx.permute(2, 0, 1,3).flatten(-2,-1)
            S_batch, S_skip_batch = self.scorer(self.scorerProj(ctxScore), 10240)

        # added onset prior into interval score (start frame only)
        if self.onsetPriorLambda != 0:
            pOnset = torch.sigmoid(onsetLogits)
            onsetLogPrior = torch.log(pOnset + self.onsetPriorEps) 
            onsetLogPrior = onsetLogPrior.permute(1, 0, 2)
            # onsetLogPrior shape: [T, nBatch, 88] -> [T, nBatch, 90] to match S_batch shape [nStep, nStep, nBatch, 90]
            # pad with zeros for pedal symbols (-64, -67) which don't have onsets
            onsetLogPrior = F.pad(onsetLogPrior, (2, 0), value=0.0)  # pad 2 zeros at the beginning for pedals
            S_batch = S_batch + self.onsetPriorLambda * onsetLogPrior.unsqueeze(0)
            
           
        # batch the CRF together 
        S_batch = S_batch.flatten(-2,-1)
        S_skip_batch= S_skip_batch.flatten(-2,-1)

        # with shape [*, nBatch*nSym]

        crf = CRF.NeuralSemiCRFInterval(S_batch, S_skip_batch)

        return crf, ctx, onsetLogits


    def computeOnsetSaliency(self, framesBatch):
        spec = self.onsetSpectrogram(framesBatch)       # complex spectrogram
        if spec.dim() == 5:
            # ensure freq is the last dimension
            if spec.shape[-1] != self.onsetFreqBins and spec.shape[-2] == self.onsetFreqBins:
                spec = spec.transpose(-1, -2)
            if spec.shape[-1] != self.onsetFreqBins:
                raise RuntimeError(f"Unexpected spectrogram shape: {spec.shape}")
            # [B, C, T, nWin, F] -> [B, C, T, F]
            if spec.shape[-2] == 1:
                spec = spec.squeeze(-2)
            else:
                spec = spec.mean(dim = -2)
        elif spec.dim() == 4:
            # [B, T, nWin, F] or [B, T, F, nWin] -> [B, 1, T, F]
            if spec.shape[-1] != self.onsetFreqBins and spec.shape[-2] == self.onsetFreqBins:
                spec = spec.transpose(-1, -2)
            if spec.shape[-1] != self.onsetFreqBins:
                raise RuntimeError(f"Unexpected spectrogram shape: {spec.shape}")
            if spec.shape[-2] == 1:
                spec = spec.squeeze(-2)
            else:
                spec = spec.mean(dim = -2)
            spec = spec.unsqueeze(1)
        else:
            raise RuntimeError(f"Unexpected spectrogram shape: {spec.shape}")

        if spec.shape[1] > 1:
            spec = spec.mean(dim = 1, keepdim = True)

        mag = spec.abs().pow(self.onsetPhaseMagPower)   # magnitude


        # phase and mag
        phase = torch.angle(spec)                       
        phaseDiff = phase[:, :, 1:, :] - phase[:, :, :-1, :]        # phase difference between adjacent frames
        phaseDiff = torch.atan2(torch.sin(phaseDiff), torch.cos(phaseDiff))

        saliency = phaseDiff.abs() * mag[:, :, 1:, :]   # saliency = absolute phase difference * magnitude        
        saliency = F.pad(saliency, (0, 0, 1, 0))
                      

        saliency = saliency.squeeze(1)
        return saliency


    def log_prob(self, xBatch, notesBatch):
        # xBatch: audio
        # notesBatch: notes from GT
        nBatch = xBatch.shape[0]
        xBatch = xBatch.transpose(-1,-2)
        # now with shape[nbatch, nAudioChannel, nSample]

        device = xBatch.device


        #[nBatch, nChannel, nSample]
        framesBatch = makeFrame(xBatch, self.hopSize, self.windowSize)

        # crf returned would be nBatch*nChannel flattened for batch processing
        crfBatch, ctxBatch, onsetLogits = self.processFramesBatch(framesBatch)


        # prepare groundtruth 
        intervalsBatch= []
        velocityBatch = []
        ofRefinedGTBatch = []
        ofPresenceGTBatch = []
        for notes in notesBatch:
            data = prepareIntervals(notes, self.hopSize/self.fs, self.targetMIDIPitch)
            intervalsBatch .append(data["intervals"])
            velocityBatch.append(sum(data["velocity"], []))
            ofRefinedGTBatch.append(sum(data["endPointRefine"], []))
            ofPresenceGTBatch.append(sum(data["endPointPresence"], []))


        intervalsBatch_flatten = sum(intervalsBatch , [])
        assert( len(intervalsBatch_flatten) == nBatch* len(self.targetMIDIPitch))


        pathScore = crfBatch.evalPath(intervalsBatch_flatten) 
        logZ = crfBatch.computeLogZ()
        logProb = pathScore - logZ
        logProb = logProb.view(nBatch, -1)

        # added onset BCE loss target
        onsetTarget = self.buildOnsetTarget(intervalsBatch, ctxBatch.shape[-2], device)
        # onsetLogits shape: [nBatch, T, 88], onsetTarget shape: [nBatch, T, 88]
        # onset head only predicts 88 piano keys; exclude pedal symbols from BCE
        onsetBCE = F.binary_cross_entropy_with_logits(onsetLogits, onsetTarget, reduction = "none")
        onsetBCE = onsetBCE.mean(dim = (1,2))

        # then fetch the attrbute features for all intervals

        nIntervalsAll =  sum([len(_) for _ in intervalsBatch_flatten])

        if nIntervalsAll>0:

            ctx_a_all, ctx_b_all, symIdx_all, scatterIdx_all = self.fetchIntervalFeaturesBatch(ctxBatch, intervalsBatch)


            attributeInput = torch.cat([ctx_a_all,
                                       ctx_b_all,
                                       ctx_a_all*ctx_b_all
                                       ],dim = -1)

            
            # prepare groundtruth for velocity

            velocityBatch = sum(velocityBatch, [] )
            ofRefinedGTBatch = sum(ofRefinedGTBatch, [] )
            ofPresenceGTBatch = sum(ofPresenceGTBatch, [])

            logitsVelocity = self.velocityPredictor(attributeInput)
            logitsVelocity = F.log_softmax(logitsVelocity, dim = -1)

            velocityBatch= torch.tensor(velocityBatch, dtype =torch.long, device = device)

            logProbVelocity = torch.gather(logitsVelocity, dim = -1, index = velocityBatch.unsqueeze(-1)).squeeze(-1)

            ofRefinedGTBatch = torch.tensor(ofRefinedGTBatch, device = device, dtype = torch.float)
            ofPresenceGTBatch = torch.tensor(ofPresenceGTBatch, device = device, dtype = torch.float)
            

            # shift it to [0,1]

            ofRefinedGTBatch = ofRefinedGTBatch*0.99+0.5

            ofValue, ofPresence = self.refinedOFPredictor(attributeInput).chunk(2, dim = -1)


            ofDist = torch.distributions.ContinuousBernoulli(logits=ofValue)

            logProbOF = ofDist.log_prob(ofRefinedGTBatch).sum(-1)

            ofPresenceDist = torch.distributions.Bernoulli(logits = ofPresence)

            logProbOFPresence = ofPresenceDist.log_prob(ofPresenceGTBatch).sum(-1)


            # scatter them back
            logProb = logProb.view(-1)

            
            logProb = logProb.scatter_add(-1, scatterIdx_all, logProbVelocity+ logProbOF + logProbOFPresence)

        logProb = logProb.view(nBatch, -1)

        return logProb, onsetBCE

    def computeStatsMIREVAL(self, xBatch, notesBatch):
        nBatch = xBatch.shape[0]
        xBatch = xBatch.transpose(-1,-2)

        device = xBatch.device


        #[nBatch, nChannel, nSample]
        framesBatch = makeFrame(xBatch, self.hopSize, self.windowSize)

        # get the transcription from the frames
        notesEstBatch, _ = self.transcribeFrames(framesBatch)


        assert(len(notesBatch) == len(notesEstBatch))


        # aggregate by  batch count
        metricsBatch = []
        
        nEstTotal = 0
        nGTTotal = 0 
        nCorrectTotal = 0
          
        pedal64_nGT_total = 0
        pedal64_nEst_total = 0
        pedal64_nCorrect_total = 0
        pedal64offset_nGT_total = 0
        pedal64offset_nEst_total = 0
        pedal64offset_nCorrect_total = 0
        pedal67_nGT_total = 0
        pedal67_nEst_total = 0
        pedal67_nCorrect_total = 0
        pedal67offset_nGT_total = 0
        pedal67offset_nEst_total = 0
        pedal67offset_nCorrect_total = 0
        
        noteOffset_p_total = 0.0
        noteOffset_r_total = 0.0
        noteOffset_f1_total = 0.0
        noteOffset_count = 0
        
        for est, gt in zip(notesEstBatch, notesBatch):
            metrics = compareTranscription(est, gt)
            p, r, f, _ = metrics["note"]
            pOff, rOff, fOff, _ = metrics["note+offset"]

            noteOffset_p_total += pOff
            noteOffset_r_total += rOff
            noteOffset_f1_total += fOff
            noteOffset_count += 1

            nGT = metrics["nGT"]
            nEst = metrics["nEst"]
            nCorrect = r * nGT

            nEstTotal+= nEst
            nGTTotal+= nGT
            nCorrectTotal += nCorrect
            
            # aggregate pedal metrics
            if "pedal64" in metrics:
                p64, r64, f64, _ = metrics["pedal64"]
                pedal64_nGT_total += metrics.get("pedal64nGT", 0)
                pedal64_nEst_total += metrics.get("pedal64nEst", 0)
                pedal64_nCorrect_total += r64 * metrics.get("pedal64nGT", 0)
            
            if "pedal64+offset" in metrics:
                p64o, r64o, f64o, _ = metrics["pedal64+offset"]
                pedal64offset_nGT_total += metrics.get("pedal64nGT", 0)
                pedal64offset_nEst_total += metrics.get("pedal64nEst", 0)
                pedal64offset_nCorrect_total += r64o * metrics.get("pedal64nGT", 0)
            
            if "pedal67" in metrics:
                p67, r67, f67, _ = metrics["pedal67"]
                pedal67_nGT_total += metrics.get("pedal67nGT", 0)
                pedal67_nEst_total += metrics.get("pedal67nEst", 0)
                pedal67_nCorrect_total += r67 * metrics.get("pedal67nGT", 0)
            
            if "pedal67+offset" in metrics:
                p67o, r67o, f67o, _ = metrics["pedal67+offset"]
                pedal67offset_nGT_total += metrics.get("pedal67nGT", 0)
                pedal67offset_nEst_total += metrics.get("pedal67nEst", 0)
                pedal67offset_nCorrect_total += r67o * metrics.get("pedal67nGT", 0)


        noteOffset_precision = noteOffset_p_total / noteOffset_count if noteOffset_count > 0 else 0.0
        noteOffset_recall = noteOffset_r_total / noteOffset_count if noteOffset_count > 0 else 0.0
        noteOffset_f1 = noteOffset_f1_total / noteOffset_count if noteOffset_count > 0 else 0.0
        
        stats = {
                "nGT": nGTTotal,
                "nEst": nEstTotal, 
                "nCorrect": nCorrectTotal,
                "noteOffset_precision": noteOffset_precision,
                "noteOffset_recall": noteOffset_recall,
                "noteOffset_f1": noteOffset_f1,
                "pedal64_nGT": pedal64_nGT_total,
                "pedal64_nEst": pedal64_nEst_total,
                "pedal64_nCorrect": pedal64_nCorrect_total,
                "pedal64offset_nGT": pedal64offset_nGT_total,
                "pedal64offset_nEst": pedal64offset_nEst_total,
                "pedal64offset_nCorrect": pedal64offset_nCorrect_total,
                "pedal67_nGT": pedal67_nGT_total,
                "pedal67_nEst": pedal67_nEst_total,
                "pedal67_nCorrect": pedal67_nCorrect_total,
                "pedal67offset_nGT": pedal67offset_nGT_total,
                "pedal67offset_nEst": pedal67offset_nEst_total,
                "pedal67offset_nCorrect": pedal67offset_nCorrect_total,
                }

        return stats


    def computeStats(self, xBatch, notesBatch):
        nBatch = xBatch.shape[0]
        xBatch = xBatch.transpose(-1,-2)

        device = xBatch.device


        #[nBatch, nChannel, nSample]
        framesBatch = makeFrame(xBatch, self.hopSize, self.windowSize)

        # crf returned would be nBatch*nChannel flattened for batch processing
        crfBatch, ctxBatch, _ = self.processFramesBatch(framesBatch)

        path = crfBatch.decode()

        intervalsBatch= []
        velocityBatch = []
        ofRefinedGTBatch = []
        for notes in notesBatch:
            data = prepareIntervals(notes, self.hopSize/self.fs, self.targetMIDIPitch)
            intervalsBatch .append(data["intervals"])
            velocityBatch.append(sum(data["velocity"], []))
            ofRefinedGTBatch.append(sum(data["endPointRefine"], []))

        intervalsBatch_flatten = sum(intervalsBatch , [])
        assert( len(intervalsBatch_flatten) == nBatch* len(self.targetMIDIPitch))


        # then compare intervals and path
        assert(len(path) == len(intervalsBatch_flatten))
            
        
        statsAll = [compareBracket(l1,l2) for l1, l2 in zip(path, intervalsBatch_flatten)]

        nGT = sum([_[0] for _ in statsAll])
        nEst = sum([_[1] for _ in statsAll])
        nCorrect= sum([_[2] for _ in statsAll])

        
        # omit pedal
        statsFramewiseAll = [compareFramewise(l1,l2) for l1, l2 in zip(path, intervalsBatch_flatten)]

        nGTFramewise = sum([_[0] for _ in statsFramewiseAll])
        nEstFramewise = sum([_[1] for _ in statsFramewiseAll])
        nCorrectFramewise = sum([_[2] for _ in statsFramewiseAll])


        # then make forced predictions about velocity and refined onset offset

        ctx_a_all, ctx_b_all, symIdx_all, scatterIdx_all = self.fetchIntervalFeaturesBatch(ctxBatch, intervalsBatch)

        attributeInput = torch.cat([ctx_a_all,
                                   ctx_b_all,
                                   ctx_a_all*ctx_b_all,
                                   ],dim = -1)


        logitsVelocity = self.velocityPredictor(attributeInput)
        pVelocity = F.softmax(logitsVelocity, dim = -1)

        
        #MSE
        w = torch.arange(128, device = device)
        velocity = (pVelocity*w).sum(-1)


        ofValue, _ = self.refinedOFPredictor(attributeInput).chunk(2, dim = -1)
        ofDist = torch.distributions.ContinuousBernoulli(logits=ofValue)

        ofValue = (ofDist.mean-0.5)/0.99
        ofValue = torch.clamp(ofValue, -0.5, 0.5)


        velocityBatch = sum(velocityBatch, [] )
        velocityBatch= torch.tensor(velocityBatch, dtype =torch.long, device = device)

        ofRefinedGTBatch = sum(ofRefinedGTBatch, [] )
        ofRefinedGTBatch = torch.tensor(ofRefinedGTBatch, device = device, dtype = torch.float)
        # compare p velocity with ofValue


        # ofValue-of
        seOF = (ofValue-ofRefinedGTBatch).pow(2).sum()
        seVelocity= (velocity-velocityBatch).pow(2).sum()


        stats = {
                "nGT": nGT,
                "nEst": nEst, 
                "nCorrect": nCorrect,
                "nGTFramewise": nGTFramewise,
                "nEstFramewise": nEstFramewise, 
                "nCorrectFramewise": nCorrectFramewise,
                "seVelocityForced": seVelocity.item(),
                "seOFForced": seOF.item(),
                }


        return stats

    def fetchIntervalFeaturesBatch(self, ctxBatch, intervalsBatch):
        # ctx: [N, SYM, T, D]
        ctx_a_all = []
        ctx_b_all = []
        symIdx_all = []
        scatterIdx_all = []
        device = ctxBatch.device
        T = ctxBatch.shape[-2]

        for idx, curIntervals in enumerate(intervalsBatch):
            nIntervals =len(sum(curIntervals, []))
            if nIntervals>0:
                symIdx = torch.tensor(listToIdx(curIntervals), dtype=torch.long, device = device)
                symIdx_all.append(symIdx)

                scatterIdx_all.append(idx*len(self.targetMIDIPitch)+ symIdx)

                indices = torch.tensor(sum(curIntervals, []), dtype =torch.long, device = device)

                ctx_a = ctxBatch[idx].flatten(0,1).index_select(dim = 0, index = indices[:, 0]+ symIdx*T)
                ctx_b = ctxBatch[idx].flatten(0,1).index_select(dim = 0, index = indices[:, 1]+ symIdx*T)

                ctx_a_all.append(ctx_a)
                ctx_b_all.append(ctx_b)

        ctx_a_all = torch.cat(ctx_a_all, dim = 0)
        ctx_b_all = torch.cat(ctx_b_all, dim = 0)
        symIdx_all= torch.cat(symIdx_all, dim = 0)
        scatterIdx_all= torch.cat(scatterIdx_all, dim = 0)

        return ctx_a_all, ctx_b_all, symIdx_all, scatterIdx_all


    def buildOnsetTarget(self, intervalsBatch, T, device):
        nBatch = len(intervalsBatch)
        
        onsetTarget = torch.zeros((nBatch, self.nKeys, T), device = device)
        for b, intervalsBySym in enumerate(intervalsBatch):
            for key_idx in range(self.nKeys):
                symIdx = key_idx + self.nPedals  # pedals 2개 스킵
                if symIdx >= len(intervalsBySym):
                    break

                intervals = intervalsBySym[symIdx]
            
                if len(intervals) == 0:
                    continue
                starts = [start for start, _ in intervals if 0 <= start < T]
                if len(starts) > 0:
                    onsetTarget[b, key_idx, starts] = 1.0
        return onsetTarget.permute(0, 2, 1)


    def transcribeFrames(self,framesBatch, forcedStartPos= None, velocityCriteron = "hamming", onsetBound = None, lastFrameIdx = None):
        device = framesBatch.device
        nBatch=  framesBatch.shape[0]
        crfBatch, ctxBatch, _ = self.processFramesBatch(framesBatch)
        nSymbols = len(self.targetMIDIPitch)
        nFrame = framesBatch.shape[-2]

        if lastFrameIdx is None:
            lastFrameIdx = nFrame-1


        path = crfBatch.decode(forcedStartPos = forcedStartPos, forward=False)

        assert(nSymbols*nBatch == len(path))

        # also get the last position for each path for forced decoding
        if onsetBound is not None:
            path = [[e for e in _ if e[0]<onsetBound] for _ in path]
        

        # then predict attributes associated with frames

        # obtain segment features

        nIntervalsAll =  sum([len(_) for _ in path])

        intervalsBatch = []
        for idx in range(nBatch):
            curIntervals =  path[idx*nSymbols: (idx+1)*nSymbols]
            intervalsBatch.append(curIntervals)
       
        if nIntervalsAll == 0:
            # nothing detected, return empty
            return [[] for _ in range(nBatch)], [0 for _ in range(len(path))]


        # then predict the attribute set

        ctx_a_all, ctx_b_all, symIdx_all, scatterIdx_all = self.fetchIntervalFeaturesBatch(ctxBatch, intervalsBatch)


        attributeInput = torch.cat([ctx_a_all,
                                   ctx_b_all,
                                   ctx_a_all*ctx_b_all,
                                   ],dim = -1)


        logitsVelocity = self.velocityPredictor(attributeInput)
        pVelocity = F.softmax(logitsVelocity, dim = -1)

        
        #MSE
        if velocityCriteron == "mse":
            w = torch.arange(128, device = device)
            velocity = (pVelocity*w).sum(-1)
        elif velocityCriteron == "match":
            #TODO: Minimal risk 
            # predict velocity, readout by minimizing the risk
            # 0.1 is usually the tolerance for the velocity, so....
            
            # It will never make so extreme predictions

            # create the risk matrix
            w = torch.arange(128, device = device)

            # [Predicted, Actual]

            tolerance = 0.1* 128
            utility = ((w.unsqueeze(1)- w.unsqueeze(0)).abs()<tolerance).float()

            r = pVelocity@utility

            velocity = torch.argmax(r, dim = -1)


        elif velocityCriteron == "hamming":
            velocity = torch.argmax(pVelocity, dim = -1)

        elif velocityCriteron == "mae":
            # then this time return the median
            pCum = pVelocity.cumsum(-1)
            tmp = (pCum-0.5)>0
            w2 = torch.arange(128, 0. ,-1, device = device)

            velocity = torch.argmax(tmp*w2, dim = -1)


        else:
            raise Exception("Unrecognized criterion: {}".format(velocityCriteron))

        
        ofValue, ofPresence = self.refinedOFPredictor(attributeInput).chunk(2, dim = -1)
        ofDist = torch.distributions.ContinuousBernoulli(logits=ofValue)

        ofValue = (ofDist.mean-0.5)/0.99
        ofValue = torch.clamp(ofValue, -0.5, 0.5)

        ofPresence = ofPresence>0



        velocity = velocity.cpu().detach().tolist()
        ofValue = ofValue.cpu().detach().tolist()
        ofPresence = ofPresence.cpu().detach().tolist()

        assert(len(velocity) == len(ofValue))
        assert(len(velocity) == nIntervalsAll)
         

        nCount = 0 

        notes = [[] for _ in range(nBatch)]

        frameDur = self.hopSize/self.fs

        # the last offset
        lastP = []

        for idx in range(nBatch):
            curIntervals = intervalsBatch[idx]


            for j, eventType in enumerate(self.targetMIDIPitch):
                lastEnd = 0
                curLastP = 0

                for k, aInterval in enumerate(curIntervals[j]):
                    isLast = (k == (len(curIntervals[j])-1) )
                    
                    curVelocity = velocity[nCount]

                    curOffset = ofValue[nCount]
                    start = (aInterval[0]+ curOffset[0] )*frameDur
                    end = (aInterval[1]+ curOffset[1])*frameDur

                    # ofPresence prediction is only used to distinguish the corner case that either onset or offset happens exactly on the first/last frame.

                    hasOnset = (aInterval[0]>0) or ofPresence[nCount][0]
                    hasOffset = (aInterval[1]<lastFrameIdx) or ofPresence[nCount][1]

                    assert(aInterval[0]>= 0)
                    start = max(start, lastEnd)
                    end = max(end, start+1e-8)
                    lastEnd = end
                    curNote = Note(
                         start = start,
                         end = end,
                         pitch = eventType,
                         velocity = curVelocity,
                         hasOnset = hasOnset,
                         hasOffset = hasOffset)
                    
                    notes[idx].append(curNote)

                    if hasOffset:
                        curLastP = aInterval[1]


                    nCount+= 1

                lastP.append(curLastP)

            notes[idx].sort(key = lambda x: (x.start, x.end,x.pitch))

        return notes, lastP


    def transcribe(self, x, stepInSecond = None, segmentSizeInSecond = None, discardSecondHalf=False, mergeIncompleteEvent = True):


        if stepInSecond is None and segmentSizeInSecond is None:
            stepInSecond = self.segmentHopSizeInSecond
            segmentSizeInSecond = self.segmentSizeInSecond

        x= x.transpose(-1,-2)

        # gain normalization

        padTimeBegin = (segmentSizeInSecond-stepInSecond)

        x = F.pad(x, (math.ceil(padTimeBegin*self.fs), math.ceil(self.fs* (padTimeBegin))))

        nSample = x.shape[-1]
        

        eventsAll= []

        eventsByType= defaultdict(list)
        startFrameIdx = math.floor(padTimeBegin*self.fs/self.hopSize)
        startPos = [startFrameIdx]* len(self.targetMIDIPitch)

        stepSize = math.ceil(stepInSecond*self.fs/self.hopSize)*self.hopSize
        segmentSize = math.ceil(segmentSizeInSecond*self.fs)

        for i in range(0, nSample, stepSize):

            j = min(i+ segmentSize, nSample)


            beginTime = (i)/ self.fs -padTimeBegin

            curSlice = x[:, i:j]
            if curSlice.shape[-1]< segmentSize:
                # pad to the segmentSize
                curSlice = F.pad(curSlice, (0, segmentSize- curSlice.shape[-1]))


            curFrames = makeFrame(curSlice, self.hopSize, self.windowSize)

            lastFrameIdx = round(segmentSize/self.hopSize)
            # # print(curSlice.shape)
            # # print(startPos)
            if discardSecondHalf:
                onsetBound = stepSize
            else:
                onsetBound = None

            curEvents, lastP = self.transcribeFrames(curFrames.unsqueeze(0), forcedStartPos = startPos, velocityCriteron = "hamming", onsetBound= onsetBound, lastFrameIdx = lastFrameIdx)
            curEvents = curEvents[0]


            startPos = []
            for k in lastP:
                startPos.append(max(k-int(stepSize/self.hopSize), 0))

            # # shift all notes by beginTime
            for e in  curEvents:
                e.start += beginTime
                e.end  += beginTime 

                e.start = max(e.start, 0)
                e.end = max(e.end, e.start)


            for e in curEvents:
                if mergeIncompleteEvent:
                    if len(eventsByType[e.pitch])>0:
                        last_e = eventsByType[e.pitch][-1]

                        # test if e overlap with the last event 
                        if e.start < last_e.end:


                            if e.hasOnset or e.pitch < 0: #and e.hasOffset:  # pedals (pitch < 0) don't need onset
                                eventsByType[e.pitch][-1] = e
                            else:
                                # merge two events
                                eventsByType[e.pitch][-1].hasOffset = e.hasOffset
                                eventsByType[e.pitch][-1].end = max(e.end, last_e.end)

                            continue


                if e.hasOnset or e.pitch < 0:  # pedals (pitch < 0) don't need onset
                    eventsByType[e.pitch].append(e)
            

            eventsAll.extend(curEvents)

        # handling incomplete events in the last segment
        for eventType in eventsByType:
            if len(eventsByType[eventType])>0:
                eventsByType[eventType][-1].hasOffset = True

        # flatten all events
        eventsAll = sum(eventsByType.values(), [])


        # post filtering - keep events with offset, or pedals (pitch < 0) which may not have offset
        eventsAll = [n for n in eventsAll if n.hasOffset or n.pitch < 0]

        eventsAll = resolveOverlapping(eventsAll)


        return eventsAll


if __name__ == "__main__":
    device = "cuda"
    model = TranskunPhase(Config()).to(device)
    print("#Param(M):", computeParamSize(model))


