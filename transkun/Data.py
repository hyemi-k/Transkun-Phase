import math
import copy
import glob
from multiprocessing.sharedctypes import Value
from tkinter import E
import numpy as np
from pathlib import Path
import time
import os
import wave

import json
import pretty_midi
import pickle
import torch
import random
from collections import defaultdict, deque
import csv

from scipy.io import wavfile
import scipy.io
from tqdm import tqdm
import librosa

# a local definition of the midi note object
class Note:
    def __init__(self, start, end, pitch, velocity, hasOnset=True, hasOffset=True):
        self.start = start
        self.end = end
        self.pitch = pitch
        self.velocity = velocity
        self.hasOnset = hasOnset 
        self.hasOffset = hasOffset

    def __repr__(self):
        return str(self.__dict__)


def parseControlChangeSwitch(ccSeq, controlNumber, onThreshold = 64, endT = None):

    runningStatus = False

    seqEvent = []

    currentEvent = None
    currentStatus = False

    time = 0

    for c in ccSeq:
        if c.number == controlNumber:
            time = c.time
            if c.value>=onThreshold:
                currentStatus = True
            else:
                currentStatus = False
        
        if runningStatus != currentStatus:
            if currentStatus == True:
                #use negative number as pitch for the control change event
                # the velocity of a pedal is normalized to 0-1, where values smaller than off is cut off
                currentEvent = Note(time, None, -controlNumber, 127)
            else:
                currentEvent.end = time
                seqEvent.append(currentEvent)


        runningStatus = currentStatus


    if runningStatus and endT is not None:
        # process the case where the state is not closed off at the end
        currentEvent.end = max(endT, time)
        if currentEvent.end > currentEvent.start:
            seqEvent.append(currentEvent)

            
    return seqEvent

def parseEventAll(notesList, ccList, supportedCC = [64, 66, 67], extendSustainPedal = True, pedal_ext_offset = 0.0):
    
    # CC 64: sustain
    # CC 66: sostenuto
    # CC 67: una conda
    # normalize all velocity of notes

    notesList = [ Note(**n.__dict__) for n in notesList]
    notesList.sort(key = lambda x: (x.start, x.end,x.pitch))

    for n in notesList:
        assert n.start < n.end


    # get the ending time of the last note event for the missing off event at the boundary 
    lastT = max([n.end for n in notesList])


    if extendSustainPedal:
        # currently ignore cc 66
        sustainEvents = parseControlChangeSwitch(ccList, controlNumber = 64, endT = lastT)
        sustainEvents.sort(key = lambda x: (x.start, x.end,x.pitch))

        if pedal_ext_offset != 0.0:
            for n in sustainEvents:
                n.start += pedal_ext_offset
                n.end += pedal_ext_offset

        notesList = extendPedal(notesList, sustainEvents)
    
    else:
        notesList = resolveOverlapping(notesList)
    validateNotes(notesList)


    eventSeqs = [notesList]
    # parse CC 64 for 

    for ccNum in supportedCC:
        ccSeq = parseControlChangeSwitch(ccList, controlNumber = ccNum, endT=lastT)
        eventSeqs.append(ccSeq)
    
    events = sum(eventSeqs, [])

    # sort all events by the beginning
    events.sort(key = lambda x: (x.start, x.end,x.pitch))


    return events
     
def extendPedal(note_events, pedal_events):
        note_events.sort(key = lambda x: (x.start, x.end,x.pitch))
        pedal_events.sort(key = lambda x: (x.start, x.end,x.pitch))
        ex_note_events = []

        idx = 0     

        buffer_dict = {}
        nIn = len(note_events)
        

        for note_event  in note_events:

            midi_note = note_event.pitch
            if midi_note in buffer_dict.keys():
                _idx = buffer_dict[midi_note]
                if ex_note_events[_idx].end > note_event.start:
                    ex_note_events[_idx].end = note_event.start


            for curPedal in pedal_events:
                if note_event.end< curPedal.end and note_event.end>curPedal.start:
                    note_event.end = curPedal.end

            
            buffer_dict[midi_note] = idx
            idx += 1
            ex_note_events.append(note_event)

        ex_note_events.sort(key = lambda x: (x.start, x.end,x.pitch))

        nOut = len(ex_note_events)
        assert(nOut == nIn)

        ex_note_events = resolveOverlapping(ex_note_events)
        validateNotes(ex_note_events)
        return ex_note_events

def resolveOverlapping(note_events):
    note_events.sort(key = lambda x: (x.start, x.end,x.pitch))

    ex_note_events = []

    idx = 0     

    buffer_dict = {}
    

    for note_event  in note_events:

        midi_note = note_event.pitch

        if midi_note in buffer_dict.keys():
            _idx = buffer_dict[midi_note]
            if ex_note_events[_idx].end > note_event.start:
                ex_note_events[_idx].end = note_event.start


        buffer_dict[midi_note] = idx
        idx += 1

        ex_note_events.append(note_event)

    ex_note_events.sort(key = lambda x: (x.start, x.end,x.pitch))

    # else:

    n1 = len(ex_note_events)
    error_notes = [n for n in ex_note_events if not n.start<n.end]
    ex_note_events = [n for n in ex_note_events if n.start<n.end]
    n2 = len(ex_note_events)
    if n1!=n2:
        print("!!!!!!!!!!!!!!!!!!!!!!!!!")
        print(error_notes)


    validateNotes(ex_note_events)
    return ex_note_events


def validateNotes(notes):
    pitches = defaultdict(list)
    for n in notes:
        if len(pitches[n.pitch])>0:
            nPrev = pitches[n.pitch][-1]
            assert n.start >= nPrev.end, str(n)+ str(nPrev)
        
        assert n.start < n.end, n

        pitches[n.pitch].append(n)


def createIndexEvents(eventList):
    from ncls import FNCLS
    # internally uses ncls package
    starts = np.array([_.start for _ in eventList])
    ends = np.array([_.end for _ in eventList])

    index = FNCLS(starts, ends, np.arange(len(eventList)))

    return index


def querySingleInterval(start, end, index):
    starts = np.array([start], dtype = np.double)
    ends = np.array([end], dtype = np.double)
    queryIds = np.array([0])
    r_id, r_loc = index.all_overlaps_both(starts, ends, queryIds)

    return r_loc


def createDataset(datasetPath, extendPedal = True):

    # create dataset 


    filenameAll = []

    samplesAll = []

    for path in Path(datasetPath).rglob('*/*.midi'):
        t1 = time.time()
        # also find the correspoding audio file

        
        midiFile = pretty_midi.PrettyMIDI(str(path))
        assert(len(midiFile.instruments) == 1)

        inst = midiFile.instruments[0]
        events = parseEventAll(inst.notes, inst.control_changes, extendPedal)

        t2 = time.time()
        # also read meta info from the wav file

        relPath = path.relative_to(datasetPath)

        wavPath = path.with_suffix(".wav")

        with wave.open(str(wavPath)) as f:
            fs = f.getframerate()
            nSamples = f.getnframes()
            nChannel = f.getnchannels()

        
        # read meta information about the wav file
        print(relPath)
        print("nSamples:{} fs:{} nChannel:{}".format(nSamples, fs, nChannel))

        sample = {"relPath": relPath, "nSamples":nSamples, "fs": fs, "nChannel": nChannel, "notes":  events}
        samplesAll.append(sample)

    return samplesAll

def parseMIDIFile(midiPath, extendSustainPedal=False, pedal_ext_offset = 0.0):
    # hack for the maps dataset
    pretty_midi.pretty_midi.MAX_TICK = 1e10
    
    midiFile = pretty_midi.PrettyMIDI(midiPath)


    assert(len(midiFile.instruments) == 1)

    inst = midiFile.instruments[0]
    events = parseEventAll(inst.notes, inst.control_changes, extendSustainPedal=extendSustainPedal, pedal_ext_offset = pedal_ext_offset)
    return events


def createDatasetMaestro(datasetPath, datasetMetaJsonPath, extendSustainPedal=True):
    datasetMetaJsonPath = Path(datasetMetaJsonPath)

    samplesAll = []

    with datasetMetaJsonPath.open() as f:
        metaInfo = json.load(f)
        for e in metaInfo:
            print(e)
            e = dict(e)
            midiPath = os.path.join(datasetPath, e["midi_filename"])
            audioPath = os.path.join(datasetPath, e["audio_filename"])
            
            midiFile = pretty_midi.PrettyMIDI(midiPath)
            assert(len(midiFile.instruments) == 1)

            inst = midiFile.instruments[0]
            if len(midiFile.instruments)>1:
                raise Exception("contains more than one track")
            events = parseEventAll(inst.notes, inst.control_changes, extendSustainPedal=extendSustainPedal)


            with wave.open(audioPath) as f:
                fs = f.getframerate()
                nSamples = f.getnframes()
                nChannel = f.getnchannels()


            e["notes"] = events
            e["fs"] = fs
            e["nSamples"] = nSamples
            e["nChannel"] = nChannel
            samplesAll.append(e)

    return samplesAll

def createDatasetMaestroCSV(datasetPath, datasetMetaCSVPath, extendSustainPedal=True):
    datasetMetaCSVPath = Path(datasetMetaCSVPath)

    samplesAll = []

    with datasetMetaCSVPath.open() as f:
        metaInfo = csv.DictReader(f)
        for e in metaInfo:
            print(e)
            midiPath = os.path.join(datasetPath, e["midi_filename"])
            audioPath = os.path.join(datasetPath, e["audio_filename"])
            
            midiFile = pretty_midi.PrettyMIDI(midiPath)
            assert(len(midiFile.instruments) == 1)

            inst = midiFile.instruments[0]
            if len(midiFile.instruments)>1:
                raise Exception("contains more than one track")
            events = parseEventAll(inst.notes, inst.control_changes, extendSustainPedal=extendSustainPedal)

            # read meta info
            with wave.open(audioPath) as f:
                fs = f.getframerate()
                nSamples = f.getnframes()
                nChannel = f.getnchannels()


            e["notes"] = events
            e["fs"] = fs
            e["nSamples"] = nSamples
            e["nChannel"] = nChannel
            samplesAll.append(e)

    return samplesAll


_WAV_PCM_DTYPES = {1: np.int8, 2: np.int16, 4: np.int32}


def _pad_audio_slice(result, lPad, rPad, normalize):
    if normalize:
        if np.issubdtype(result.dtype, np.floating):
            result = result.astype(np.float32, copy=False)
        else:
            tMax = np.iinfo(result.dtype).max
            result = np.divide(result, tMax, dtype=np.float32)
    if lPad > 0 or rPad > 0:
        result = np.pad(result, ((lPad, rPad), (0, 0)), "constant")
    return result


def readAudioSlice(audioPath, begin, end, normalize=True):
    # Seek and read only [begin, end). scipy mmap fails on ~2–4GB wavs
    # (signed 32-bit data-chunk size), e.g. long Symphony recordings.
    try:
        with wave.open(str(audioPath), "rb") as wf:
            fs = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            if sampwidth not in _WAV_PCM_DTYPES:
                raise wave.Error(f"unsupported sampwidth={sampwidth}")

            b = int(math.floor(begin * fs))
            e = int(math.floor(end * fs))
            if e < b:
                e = b
            start = max(b, 0)
            stop = min(e, n_frames)
            n_read = max(stop - start, 0)

            if n_read > 0:
                wf.setpos(start)
                raw = wf.readframes(n_read)
                result = np.frombuffer(raw, dtype=_WAV_PCM_DTYPES[sampwidth]).copy()
                if n_channels > 1:
                    usable = (result.size // n_channels) * n_channels
                    result = result[:usable].reshape(-1, n_channels)
                else:
                    result = result.reshape(-1, 1)
            else:
                result = np.zeros((0, n_channels), dtype=_WAV_PCM_DTYPES[sampwidth])

            return _pad_audio_slice(result, max(-b, 0), max(e - n_frames, 0), normalize), fs
    except (wave.Error, EOFError, OSError, ValueError):
        pass

    from scipy.io import wavfile

    fs, data = wavfile.read(audioPath, mmap=True)
    b = int(math.floor(begin * fs))
    e = int(math.floor(end * fs))
    if e < b:
        e = b
    if data.ndim == 1:
        data = data[:, np.newaxis]
    n_frames = data.shape[0]
    result = data[max(b, 0): min(e, n_frames), :]
    return _pad_audio_slice(result, max(-b, 0), max(e - n_frames, 0), normalize), fs

# resolution can be as high as 32767, however it may not be supported by certain DAW
def writeMidi(notes, resolution = 960): 
    validateNotes(notes)
    outputMidi = pretty_midi.PrettyMIDI(resolution=resolution)

    piano_program = pretty_midi.instrument_name_to_program('Acoustic Grand Piano')
    piano= pretty_midi.Instrument(program = piano_program)


    for note in notes:
        if note.pitch>0:
            note = pretty_midi.Note(start = note.start,
                                    end = note.end,
                                    pitch = note.pitch,
                                    velocity = note.velocity)
            piano.notes.append(note)
        else:
            cc_on = pretty_midi.ControlChange(-note.pitch, note.velocity, note.start)
            cc_off = pretty_midi.ControlChange(-note.pitch, 0, note.end)

            piano.control_changes.append(cc_on)
            piano.control_changes.append(cc_off)
            
            
    outputMidi.instruments.append(piano)
    return outputMidi


_REPO_ROOT = Path(__file__).resolve().parent.parent
# Same locations as `python -m transkun.download_data` (data-root / symphony-audio).
DEFAULT_MAESTRO_PATH = str(_REPO_ROOT / "data" / "maestro-v3.0.0")
DEFAULT_SYMPHONY_AUDIO_PATH = str(_REPO_ROOT / "data" / "symphony" / "audio")
DEFAULT_SYMPHONY_MANIFEST_PATH = str(_REPO_ROOT / "data" / "symphony" / "manifest.csv")
DEFAULT_CACHE_PATH = str(_REPO_ROOT / "data" / "cache")
TARGET_FS = 44100


def _missing_data_hint(kind):
    return (
        f"{kind} data not found. Download first:\n"
        "  python -m transkun.download_data"
    )


def resolve_maestro_paths(maestroPath=None):
    maestroPath = maestroPath or os.environ.get("MAESTRO_PATH", DEFAULT_MAESTRO_PATH)
    maestroPath = os.path.abspath(maestroPath)
    csvPath = os.path.join(maestroPath, "maestro-v3.0.0.csv")
    if not os.path.isfile(csvPath):
        nested = os.path.join(maestroPath, "maestro-v3.0.0", "maestro-v3.0.0.csv")
        if os.path.isfile(nested):
            maestroPath = os.path.join(maestroPath, "maestro-v3.0.0")
            csvPath = nested
    if not os.path.isfile(csvPath):
        raise FileNotFoundError(_missing_data_hint("MAESTRO v3") + f"\nLooked for {csvPath}")
    return maestroPath, csvPath


def ensureMaestroAnnotationCache(
    maestroPath=None,
    cachePath=None,
    split="train",
    extendSustainPedal=True,
):
    maestroPath, csvPath = resolve_maestro_paths(maestroPath)
    cachePath = cachePath or os.environ.get("MAESTRO_CACHE_PATH", DEFAULT_CACHE_PATH)
    os.makedirs(cachePath, exist_ok=True)
    picklePath = os.path.join(cachePath, f"maestro_v3_{split}.pickle")
    if os.path.isfile(picklePath):
        return maestroPath, picklePath

    pretty_midi.pretty_midi.MAX_TICK = 1e10
    samples = []
    with open(csvPath, encoding="utf-8-sig") as f:
        rows = [row for row in csv.DictReader(f) if row.get("split") == split]
    if not rows:
        raise ValueError(f"No MAESTRO rows for split={split} in {csvPath}")

    for row in tqdm(rows, desc=f"Indexing MAESTRO {split} MIDI"):
        midiPath = os.path.join(maestroPath, row["midi_filename"])
        audioPath = os.path.join(maestroPath, row["audio_filename"])
        if not os.path.isfile(audioPath):
            raise FileNotFoundError(f"Missing MAESTRO audio: {audioPath}")
        midiFile = pretty_midi.PrettyMIDI(midiPath)
        if len(midiFile.instruments) < 1:
            raise ValueError(f"No instruments in {midiPath}")
        inst = midiFile.instruments[0]
        events = parseEventAll(inst.notes, inst.control_changes, extendSustainPedal=extendSustainPedal)
        with wave.open(audioPath) as wf:
            fs = wf.getframerate()
            nSamples = wf.getnframes()
            nChannel = wf.getnchannels()
        entry = dict(row)
        entry["notes"] = events
        entry["fs"] = fs
        entry["nSamples"] = nSamples
        entry["nChannel"] = nChannel
        samples.append(entry)

    with open(picklePath, "wb") as f:
        pickle.dump(samples, f, pickle.HIGHEST_PROTOCOL)
    print(f"Wrote MAESTRO {split} annotation cache: {picklePath} ({len(samples)} pieces)")
    return maestroPath, picklePath


def loadSymphonyTracks(symphonyPath=None, manifestPath=None):
    symphonyPath = symphonyPath or os.environ.get("SYMPHONY_PATH", DEFAULT_SYMPHONY_AUDIO_PATH)
    manifestPath = manifestPath or os.environ.get("SYMPHONY_MANIFEST", DEFAULT_SYMPHONY_MANIFEST_PATH)
    tracks = []

    if manifestPath and os.path.isfile(manifestPath):
        with open(manifestPath, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                path = row.get("path") or ""
                if not path:
                    continue
                if not os.path.isabs(path):
                    path = os.path.normpath(path)
                    if not os.path.isfile(path):
                        path = os.path.join(symphonyPath, os.path.basename(path))
                if not os.path.isfile(path):
                    print(f"Warning: missing symphony wav listed in manifest: {path}")
                    continue
                duration = float(row["duration"]) if row.get("duration") else None
                fs = int(float(row["fs"])) if row.get("fs") else None
                nSamples = int(float(row["n_samples"])) if row.get("n_samples") else None
                if duration is None or fs is None or nSamples is None:
                    with wave.open(path) as wf:
                        fs = wf.getframerate()
                        nSamples = wf.getnframes()
                        duration = nSamples / fs
                tracks.append(
                    {
                        "path": path,
                        "fs": fs,
                        "nSamples": nSamples,
                        "duration": duration,
                        "video_id": row.get("video_id", ""),
                    }
                )

    if not tracks:
        paths_wav = sorted(glob.glob(os.path.join(symphonyPath, "*.wav")))
        for path in paths_wav:
            with wave.open(path) as wf:
                fs = wf.getframerate()
                nSamples = wf.getnframes()
            tracks.append(
                {
                    "path": path,
                    "fs": fs,
                    "nSamples": nSamples,
                    "duration": nSamples / float(fs),
                    "video_id": os.path.splitext(os.path.basename(path))[0],
                }
            )

    if not tracks:
        raise FileNotFoundError(_missing_data_hint("Symphony") + f"\nLooked in {symphonyPath}")
    return tracks


def sampleWindowBegin(duration, chunkSize, rng=None):
    rng = rng if rng is not None else random
    if duration <= chunkSize:
        return 0.0
    return rng.random() * (duration - chunkSize)


def resampleAudio(audio, fs, target_fs):
    if fs == target_fs:
        return audio
    import soxr

    return soxr.resample(audio, fs, target_fs)


def matchAudioPair(piano, violin):
    if piano.ndim == 1:
        piano = piano[:, np.newaxis]
    if violin.ndim == 1:
        violin = violin[:, np.newaxis]

    n = min(piano.shape[0], violin.shape[0])
    piano = piano[:n]
    violin = violin[:n]

    if piano.shape[1] == violin.shape[1]:
        return piano, violin
    if piano.shape[1] == 1 and violin.shape[1] > 1:
        piano = np.repeat(piano, violin.shape[1], axis=1)
    elif violin.shape[1] == 1 and piano.shape[1] > 1:
        violin = np.repeat(violin, piano.shape[1], axis=1)
    else:
        ch = min(piano.shape[1], violin.shape[1])
        piano = piano[:, :ch]
        violin = violin[:, :ch]
    return piano, violin


def audioRms(audio):
    if audio.size == 0:
        return 0.0
    mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio
    return float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))


class DatasetMaestro:
    def __init__(self, datasetPath,  datasetAnnotationPicklePath):
        self.datasetPath = datasetPath
        self.datasetAnnotationPicklePath = datasetAnnotationPicklePath

        with open(datasetAnnotationPicklePath, "rb") as f:
            self.data = pickle.load(f)

        self.durations = [float(_["duration"]) for _ in self.data]
        for e in self.data:
            e["index"] = createIndexEvents(e["notes"])

    def __getstate__(self):
        return {"datasetPath":self.datasetPath,  "datasetAnnotationPicklePath": self.datasetAnnotationPicklePath}

    def __setstate__(self, d):
        datasetPath = d["datasetPath"]
        datasetAnnotationPicklePath = d["datasetAnnotationPicklePath"]
        self.__init__(datasetPath, datasetAnnotationPicklePath)

    def getSample(self, idx, normalize=True):
        e=self.data[idx]

        notes = e["notes"]
        audioName = e["audio_filename"]

        audioPath = e["audio_filename"]
        audioPath = os.path.join(self.datasetPath, audioPath)
        from scipy.io import wavfile
        fs, result= wavfile.read(audioPath, mmap = False)

        if normalize:
            tMax = (np.iinfo(result.dtype)).max
            result = np.divide(result, tMax, dtype=np.float32)

        return audioName, notes, result, fs


    def getPath(self, idx):
        e=self.data[idx]

        notes = e["notes"]
        audioName = e["audio_filename"]

        audioPath = e["audio_filename"]
        audioPath = os.path.join(self.datasetPath, audioPath)
        return audioPath
     

    def fetchData(self, idx, begin, end, audioNormalize, notesStrictlyContained):
        e= self.data[idx]
        
        # fetch the notes in this interval
        if end <0 and begin<0:
            noteIndices = []
        else:
            noteIndices = querySingleInterval(max(begin,0.0), max(end,0.0), e["index"])

        notes = [e["notes"][int(_)] for _ in noteIndices]


        if notesStrictlyContained:
            notes = [Note( _.start-begin,
                           _.end-begin,
                           _.pitch, _.velocity)
                           for _ in notes if _.start>=begin and _.end<end]
            
        else:
            # trim the notes by the boudnary, notes overlapping between segments will be merged during inference
            notes = [Note(max(_.start,begin) - begin,
                          min(_.end ,end) - begin, 
                          _.pitch, 
                          _.velocity,
                          _.start>=begin,
                          _.end<end)  for _ in notes]


        # fetch the corresponding audio chunk from the file

        audioPath = e["audio_filename"]
        audioPath = os.path.join(self.datasetPath, audioPath)

        audioSlice, fs = readAudioSlice(audioPath, begin,end, audioNormalize)


        return notes, audioSlice, fs

        
    def sampleSlice(self, durationInSecond, audioNormalize= True, notesStrictlyContained=True):
        # the last argument indicate whether or not to include notes that is not entirely inside the region


        # sample an entry  from the dataset 
        idx = random.choices(list(range(len(self.durations))), self.durations)[0]
        dur = self.durations[idx]

        # then sample a specific chunk inside that audio
        if dur<durationInSecond:
            begin = 0
            end = dur
        else:
            begin = random.random()*(dur-durationInSecond)
            end = begin + durationInSecond

        notes, audioSlice = self.fetchData(idx, begin,end, audioNormalize, notesStrictlyContained)

        return notes, audioSlice, fs

def sampleFromRange(valRange, log=False, triangular = False):
    l, r = valRange

    sampler = random.uniform

    if triangular:
        sampler = random.triangular

    if not log:
        v = sampler(l,r)
    else:
        l = math.log(l)
        r = math.log(r)
        v = sampler(l,r)
        v = math.exp(v)

    return v


class AugmentatorPitchShiftOnly:
    def __init__(self, sampleRate,
            pitchShiftRange = (-0.30, 0.30),
            byPassProb = 0.1
            ):
        self.sampleRate = sampleRate
        self.pitchShiftRange = pitchShiftRange
        self.byPassProb = byPassProb
    
    
    def __call__(self, x):
        if random.random()<self.byPassProb:
            return x
        nSample = x.shape[0] 
        import sox
        tfm = sox.Transformer()
        
        pitchShift = sampleFromRange(self.pitchShiftRange)
        tfm.pitch(pitchShift)

        y_out = tfm.build_array(input_array=x, sample_rate_in=self.sampleRate)

        nSampleOut  = y_out.shape[0] 

        if nSampleOut!= nSample:
            print("size changed!!")
            if nSampleOut > nSample:
                y_out = y_out[:nSample,:]
            else:
                y_out = np.pad(y_out, ((0,nSample-nSampleOut), (0,0)), 'constant')
            

        return y_out

class Augmentator:
    def __init__(self, sampleRate,
            pitchShiftRange = (-0.3, 0.3),
            reverbRange = (0,70),
            reverbRoomScale = (0, 100),
            reverbPreDelay = (0, 100),
            freqRange1 = (32, 12000),
            width_q1 = (1,4),
            gain_db1 = (-10, 5),
            noiseGain = (0, 0.01),
            contrastRange = (0, 100),
            gainRange = (0.25,4),
            byPassProb = 0.1,
            ):
        self.sampleRate = sampleRate
        self.pitchShiftRange = pitchShiftRange
        self.reverbRange = reverbRange
        self.reverbRoomScale = reverbRoomScale
        self.reverbPreDelay = reverbPreDelay

        # eq
        self.eqFreqRange1 = freqRange1
        self.eqWidthRange1 = width_q1
        self.eqGainRange1 = gain_db1

        self.noiseGain = noiseGain
        self.gainRange = gainRange
        self.contrastRange = contrastRange
        self.byPassProb=byPassProb
    

    def __call__(self, x):
        if random.random()<self.byPassProb:
            return x
        nSample = x.shape[0] 
        import sox
        tfm = sox.Transformer()
        
        pitchShift = sampleFromRange(self.pitchShiftRange, triangular=True)
        tfm.pitch(pitchShift)


        reverbAmount = sampleFromRange(self.reverbRange)
        roomScale = sampleFromRange(self.reverbRoomScale)
        predelay = sampleFromRange(self.reverbPreDelay)
        if reverbAmount>0:
            if random.random()>self.byPassProb:
                tfm.reverb(reverbAmount, room_scale = roomScale, pre_delay =predelay)


        for i in range(4):
            eq1Freq = sampleFromRange(self.eqFreqRange1, log=True)
            q1 = sampleFromRange(self.eqWidthRange1)
            gain1 = sampleFromRange(self.eqGainRange1)

            if random.random()>self.byPassProb:
                tfm.equalizer(eq1Freq, q1, gain1)

        if random.random()>self.byPassProb:
            tfm.contrast(sampleFromRange(self.contrastRange))

        y_out = tfm.build_array(input_array=x, sample_rate_in=self.sampleRate)

        noiseGain = sampleFromRange(self.noiseGain)
        gain = sampleFromRange(self.gainRange, log=True)

        if random.random()<self.byPassProb:
            noiseGain = 0


        noise =  np.random.normal(0., 1., y_out.shape).astype(np.float32)

        y_out = y_out + noiseGain*noise
        y_out = y_out*gain

        if random.random()>self.byPassProb:
            y_out = np.clip(y_out, -1,1)

        nSampleOut  = y_out.shape[0] 

        if nSampleOut!= nSample:
            print("size changed by sox!!")
            if nSampleOut > nSample:
                y_out = y_out[:nSample,:]
            else:
                y_out = np.pad(y_out, ((0,nSample-nSampleOut), (0,0)), 'constant')
            

        return y_out

class AugmentatorAudiomentations:
    def __init__(self,
                 sampleRate = 44100,
                 pitchShiftRange = (-0.2, 0.2),
                 eqDBRange =  (-3, 3),
                 snrRange = (3, 40),
                 convIRFolder = None,
                 noiseFolder = None,
                 ):
        from audiomentations import AddGaussianSNR, Compose, PitchShift,AddShortNoises, ApplyImpulseResponse, AddBackgroundNoise, SevenBandParametricEQ, PolarityInversion, Reverse, TimeStretch

        transformList = [
                    PitchShift(*pitchShiftRange, p = 0.5),
                    SevenBandParametricEQ( *eqDBRange, p = 0.5)
                ]

        self.transform = Compose(transformList)
        
        
        if convIRFolder is not None:
            irPath = Path(convIRFolder)
            fileList = list(irPath.glob(os.path.join('**','*.wav')))
            self.reverb = ApplyImpulseResponse(fileList, p = 0.5, lru_cache_size = 2000, leave_length_unchanged = True)
            print("aug: convIR enabled")
        else:
            self.reverb = None

        transformNoiseList = []
        if noiseFolder is not None:
            noisePath = Path(noiseFolder)
            fileList = list(noisePath.glob(os.path.join('**','*.wav')))

            noiseTrans = Compose([ 
                    PolarityInversion(),
                    Reverse(),
                    ])

            transformNoiseList.append( 
                    AddBackgroundNoise(
                        fileList,
                        *snrRange,
                        p = 0.5,
                        lru_cache_size = 256,
                        noise_transform = noiseTrans))

            print("aug: noise enabled")

        transformNoiseList.append(
            AddGaussianSNR(
                    min_snr_db = snrRange[0],
                    max_snr_db = snrRange[1],
                    p = 0.5)
            )

        self.transformNoise = Compose(transformNoiseList)
        self.sampleRate = sampleRate

    def __call__(self, x):


        x = copy.deepcopy(x)
        x = x.T 

        # randomly downmix channels
        if len(x.shape) == 2:
            nChannel = x.shape[0]

            weight = 2*np.random.rand(1, nChannel)-1
            weight = (weight+1e-8)/(np.sum(np.abs(weight))+1e-8)

            x = np.matmul(weight, x)
            x = x.astype(np.float32)

        x = x.squeeze(0)

        x = self.transform(x, sample_rate = self.sampleRate)

        # apply transform before impulse response
        if self.reverb is not None:
            xReverb = self.reverb(x, sample_rate = self.sampleRate)
            
            # randomize the wet/dry ratio
            alpha = random.random()

            x = alpha*x + (1-alpha)*xReverb


        x = self.transformNoise(x, sample_rate = self.sampleRate)

        x = x[None, :]

        x = x.T

        return x


class DatasetMaestroVnIterator(torch.utils.data.Dataset):
    def __init__(self,
                 hopSizeInSecond,
                 chunkSizeInSecond,                 
                 audioNormalize=True,
                 notesStrictlyContained=True,
                 ditheringFrames = True,
                 seed = 1234,
                 augmentator = None,
                 maestroPath=None,
                 symphonyPath=None,
                 cachePath=None,
                 split="train"):
        super().__init__()
        self.hopSizeInSecond = hopSizeInSecond
        self.chunkSizeInSecond = chunkSizeInSecond
        self.audioNormalize = audioNormalize
        self.notesStrictlyContained = notesStrictlyContained
        self.ditheringFrames = ditheringFrames
        self.augmentator = augmentator
        self.seed = seed
        self.split = split
        self.maestroPath = maestroPath
        self.symphonyPath = symphonyPath
        self.cachePath = cachePath

        maestroRoot, picklePath = ensureMaestroAnnotationCache(
            maestroPath=maestroPath,
            cachePath=cachePath,
            split=split,
            extendSustainPedal=True,
        )
        self.maestro = DatasetMaestro(maestroRoot, picklePath)
        self.symphony_tracks = loadSymphonyTracks(symphonyPath=symphonyPath)
        self.symphony_weights = [max(float(t["duration"]), 1e-3) for t in self.symphony_tracks]

    def load_vn(self, audio_path):		
		
        saved_data_path = audio_path.replace('.wav', '.pt')
        if os.path.exists(saved_data_path):					
            data = torch.load(saved_data_path, weights_only=False)	            
            return data
        
        else:
            raise ValueError('Need to preprocess!')
    
    def violinSlice(self, audio, shape):
        audio_length = len(audio)
        sample_start = random.randrange(audio_length-shape[0])
        sample_end = sample_start + shape[0]
        return audio[sample_start:sample_end]

    def estimate_onset_label(self, audio, hop_length=1024):
        
        
        # stereo audio
        if audio.ndim==2:
            audio = np.mean(audio, axis=1)
        

        onset_env = librosa.onset.onset_strength(y=audio, sr=44100, hop_length=hop_length)	        
        onset_env = onset_env[:-1]	

        onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=44100)	# list of onset frame number
        
                
        onset_detect = np.zeros(onset_env.shape[0])
        onset_detect[onset_frames] = 1
        
        return onset_detect

    def frame_rms(self, y, frame_length=2048, hop_length=512):
        rms_list = []        
        for i in range(0, len(y) - frame_length + 1, hop_length):
            frame = y[i:i + frame_length]
            _rms = np.sqrt(np.mean(frame**2))
            rms_list.append(_rms)
        rms = np.array(rms_list)
        rms[rms==0] = np.nan
        mean_rms = np.nanmean(rms)		
        return mean_rms


    def mean_rms_considering_silence(self, audio):						
        ts = time.time()
        
        rms = librosa.feature.rms(y=audio)		
        te = time.time()
        
        rms[rms==0] = np.nan
        mean_rms = np.nanmean(rms, axis=1)		
        return mean_rms
        
    def mix(self, pf_audio, vn_audio, r=None):
                
        mono_pf_audio = np.mean(pf_audio, axis=1)
        mono_vn_audio = np.mean(vn_audio, axis=1)          
        
        pf_rms = self.mean_rms_considering_silence(mono_pf_audio)                                
        vn_rms = self.mean_rms_considering_silence(mono_vn_audio)
        pf_rms = float(np.nan_to_num(np.mean(pf_rms), nan=0.0, posinf=0.0, neginf=0.0))
        vn_rms = float(np.nan_to_num(np.mean(vn_rms), nan=0.0, posinf=0.0, neginf=0.0))
        if pf_rms < 1e-8:
            pf_rms = 1e-8
        if vn_rms < 1e-8:
            vn_rms = 1e-8

        if r is None:
            r = random.randrange(50, 150) * 0.01		# pf : vn = 1 : 0.3~1.2
        vn_ratio = pf_rms/vn_rms * r
        vn_audio = vn_audio * vn_ratio
        MAX_PEAK = 0.99
        mix_audio = pf_audio + vn_audio
        peak = np.max(np.abs(mix_audio))
        if peak > MAX_PEAK:
            ratio = MAX_PEAK / peak
            mix_audio *= ratio
            pf_audio *= ratio
            vn_audio *= ratio

        return pf_audio, vn_audio, mix_audio, r

    def __getstate__(self):
        return {
            "hopSizeInSecond": self.hopSizeInSecond,
            "chunkSizeInSecond": self.chunkSizeInSecond,
            "audioNormalize": self.audioNormalize,
            "notesStrictlyContained": self.notesStrictlyContained,
            "ditheringFrames": self.ditheringFrames,
            "seed": self.seed,
            "augmentator": self.augmentator,
            "maestroPath": self.maestroPath,
            "symphonyPath": self.symphonyPath,
            "cachePath": self.cachePath,
            "split": self.split,
        }

    def __setstate__(self, state):
        self.__init__(**state)

    def __len__(self):
        return len(self.maestro.data)

    def _slice_symphony(self, rng=None, target_fs=TARGET_FS, min_rms=1e-4, max_tries=8):
        rng = rng if rng is not None else random
        last = None
        for _ in range(max_tries):
            track = rng.choices(self.symphony_tracks, weights=self.symphony_weights, k=1)[0]
            begin = sampleWindowBegin(track["duration"], self.chunkSizeInSecond, rng=rng)
            end = begin + self.chunkSizeInSecond
            audio, fs = readAudioSlice(track["path"], begin, end, normalize=True)
            audio = resampleAudio(audio, fs, target_fs)
            last = audio
            if audioRms(audio) >= min_rms:
                return audio, track, begin
        return last, track, begin

    def _slice_piano(self, idx, rng=None, min_rms=1e-5, max_tries=8):
        rng = rng if rng is not None else random
        duration = float(self.maestro.durations[idx])
        last = None
        for _ in range(max_tries):
            begin = sampleWindowBegin(duration, self.chunkSizeInSecond, rng=rng)
            end = begin + self.chunkSizeInSecond
            notes, pianoSlice, fs = self.maestro.fetchData(
                idx,
                begin,
                end,
                audioNormalize=self.audioNormalize,
                notesStrictlyContained=self.notesStrictlyContained,
            )
            last = (notes, pianoSlice, fs, begin)
            if audioRms(pianoSlice) >= min_rms:
                return notes, pianoSlice, fs, begin
        notes, pianoSlice, fs, begin = last
        return notes, pianoSlice, fs, begin

    def _mix_pair(self, pianoSlice, vn_audio, fs, mix_r=None):
        pianoSlice, vn_audio = matchAudioPair(pianoSlice, vn_audio)
        n_target = int(round(self.chunkSizeInSecond * fs))

        def _pad_or_crop(x, n):
            if x.shape[0] > n:
                return x[:n]
            if x.shape[0] < n:
                return np.pad(x, ((0, n - x.shape[0]), (0, 0)), mode="constant")
            return x

        pianoSlice = _pad_or_crop(pianoSlice, n_target)
        vn_audio = _pad_or_crop(vn_audio, n_target)
        vn_onset_est = self.estimate_onset_label(vn_audio, hop_length=1024)
        pf_onset_est = self.estimate_onset_label(pianoSlice, hop_length=1024)
        n = min(len(vn_onset_est), len(pf_onset_est))
        count_onset_same_time = int(np.count_nonzero(pf_onset_est[:n] * vn_onset_est[:n]))

        if self.augmentator is not None:
            pianoSlice = self.augmentator(pianoSlice)

        piano, violin, mixture, dB_ratio = self.mix(pianoSlice, vn_audio, r=mix_r)
        return mixture, count_onset_same_time, dB_ratio, fs

    def __getitem__(self, idx):
        if idx >= self.__len__():
            raise IndexError()

        notes, pianoSlice, fs, _ = self._slice_piano(idx)
        vn_audio, _, _ = self._slice_symphony(target_fs=fs)
        mixture, count_onset_same_time, _, fs = self._mix_pair(pianoSlice, vn_audio, fs)

        return {
            "notes": notes,
            "audioSlice": mixture,
            "fs": fs,
            "count_onset": count_onset_same_time,
        }
    


class DatasetMaestroVnValidationSetLoadIterator(DatasetMaestroVnIterator):
    def __init__(self,
                 hopSizeInSecond,
                 chunkSizeInSecond,                 
                 audioNormalize=True,
                 notesStrictlyContained=True,
                 ditheringFrames = True,
                 seed = 1234,
                 augmentator = None,
                 maestroPath=None,
                 symphonyPath=None,
                 cachePath=None,
                 split="validation"):
        super().__init__(
            hopSizeInSecond=hopSizeInSecond,
            chunkSizeInSecond=chunkSizeInSecond,
            audioNormalize=audioNormalize,
            notesStrictlyContained=notesStrictlyContained,
            ditheringFrames=ditheringFrames,
            seed=seed,
            augmentator=None,
            maestroPath=maestroPath,
            symphonyPath=symphonyPath,
            cachePath=cachePath,
            split=split,
        )

        rng = random.Random(seed)
        self.windows = []
        for pf_idx, duration in enumerate(self.maestro.durations):
            pf_begin = sampleWindowBegin(float(duration), self.chunkSizeInSecond, rng=rng)
            track = rng.choices(self.symphony_tracks, weights=self.symphony_weights, k=1)[0]
            vn_begin = sampleWindowBegin(track["duration"], self.chunkSizeInSecond, rng=rng)
            mix_r = rng.randrange(50, 150) * 0.01
            self.windows.append(
                {
                    "pf_idx": pf_idx,
                    "pf_begin": pf_begin,
                    "vn_path": track["path"],
                    "vn_begin": vn_begin,
                    "mix_r": mix_r,
                }
            )

    def __getstate__(self):
        state = super().__getstate__()
        state["split"] = self.split
        return state

    def __setstate__(self, state):
        self.__init__(**state)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        if idx >= self.__len__():
            raise IndexError()

        window = self.windows[idx]
        pf_idx = window["pf_idx"]
        pf_begin = window["pf_begin"]
        pf_end = pf_begin + self.chunkSizeInSecond
        notes, pianoSlice, fs = self.maestro.fetchData(
            pf_idx,
            pf_begin,
            pf_end,
            audioNormalize=self.audioNormalize,
            notesStrictlyContained=self.notesStrictlyContained,
        )
        vn_audio, vn_fs = readAudioSlice(
            window["vn_path"],
            window["vn_begin"],
            window["vn_begin"] + self.chunkSizeInSecond,
            normalize=True,
        )
        vn_audio = resampleAudio(vn_audio, vn_fs, fs)
        mixture, count_onset_same_time, _, fs = self._mix_pair(
            pianoSlice, vn_audio, fs, mix_r=window["mix_r"]
        )
        return {
            "notes": notes,
            "audioSlice": mixture,
            "fs": fs,
            "count_onset": count_onset_same_time,
        }
        
def collate_fn(batch):
    return batch


def collate_fn_batching(batch):
    notesBatch = [sample["notes"] for sample in batch]
    countonsetBatch = [sample["count_onset"] for sample in batch]
    audioSlices = [torch.from_numpy(sample["audioSlice"]) for sample in batch]

    nAudioSamplesMin = min( [_.shape[0] for _ in audioSlices])
    nAudioSamplesMax = max( [_.shape[0] for _ in audioSlices])

    assert nAudioSamplesMax-nAudioSamplesMin < 2
    
    audioSlices = [_[:nAudioSamplesMin] for _ in audioSlices]

    audioSlices = torch.stack(
            audioSlices, dim = 0)

    return {"notes": notesBatch, "audioSlices": audioSlices, "count_onset": countonsetBatch} 
    

def collate_fn_randmized_len(batch):
    batchNew = []
    r = random.random()*0.5 + 0.5

    for sample in batch:
        fs = sample["fs"]
        nSample = sample["audioSlice"].shape[0]
        sample["audioSlice"] = sample["audioSlice"][: math.ceil(nSample*r), :]

        T = math.ceil(nSample*r)/fs

        notes = [_ for _ in sample["notes"] if  _.end< T ]
        sample["notes"] = notes        
        
        batchNew.append(sample)
        

    return batchNew


def midiToKeyNumber(midiNumber):
    # piano has a midi number range of [21, 108]
    # this function maps the range to [0, 87]
    return midiNumber-21

def prepareIntervalsNoQuantize(notes, targetPitch):
    validateNotes(notes)


    # tracks of intervals indexed by pitch
    tracks = defaultdict(list)

    # split notes into tracks and then snap to the grid
    for n in notes:
        tracks[n.pitch].append(n)


    # process pitch by pitch
    intervals_all = []
    velocity_all = []
    endPointRefine_all = []
    
    for p in targetPitch:
        intervals = []
        endPointRefine = []
        velocity = []
        for n in tracks[p]:
            assert(n.start>=0),n.start
            assert(n.end>=0),n.end


            curVelocity = n.velocity


            tmp = ( n.start , n.end)

            intervals.append(tmp)
            endPointRefine.append((0, 0) )
            velocity.append(curVelocity)
                

        intervals_all.append(intervals)
        endPointRefine_all.append(endPointRefine)
        velocity_all.append(velocity)

        
    result = {"intervals": intervals_all, "endPointRefine": endPointRefine_all, "velocity": velocity_all}
    return result

def prepareIntervals(notes, hopSizeInSecond, targetPitch):
    validateNotes(notes)


    # tracks of intervals indexed by pitch
    tracks = defaultdict(list)

    # split notes into tracks and then snap to the grid
    for n in notes:
        tracks[n.pitch].append(n)


    # process pitch by pitch
    intervals_all = []
    velocity_all = []
    endPointRefine_all = []
    endPointPresence_all = []
    
    
    for p in targetPitch:
        intervals = []
        endPointRefine = []
        endPointPresence = []
        velocity = []
        for n in tracks[p]:
            assert(n.start>=0),n.start
            assert(n.end>=0),n.end

            start_quantized = int(round(n.start/hopSizeInSecond))
            end_quantized = int(round(n.end/hopSizeInSecond))


            start_refine = n.start/hopSizeInSecond - start_quantized
            end_refine = n.end/hopSizeInSecond - end_quantized

            curVelocity = n.velocity


            tmp = ( start_quantized, end_quantized)
            tmpPresence = (n.hasOnset, n.hasOffset)

            # check if two consecutive notes can be seaprated by interval representation
            if len(intervals)>0 and (start_quantized< intervals[-1][1] or (end_quantized == intervals[-1][1] and intervals[-1][0] == start_quantized) ):
                print("two notes quantized in the same frame that cannot be separated or they are overlapping: {}, {}. These two notes are merged".format(tmp, intervals[-1]))

                # asd

                # two consecutive note on event, treat as the same note, use the same velocity
                intervals[-1] = (intervals[-1][0], end_quantized)
                endPointRefine[-1] = (endPointRefine[-1][0], end_refine)
                endPointPresence[-1] = (endPointPresence[-1][0], n.hasOffset)
            else:
                intervals.append(tmp)
                endPointRefine.append((start_refine, end_refine) )
                endPointPresence.append(tmpPresence)
                velocity.append(curVelocity)
                

        intervals_all.append(intervals)
        endPointRefine_all.append(endPointRefine)
        endPointPresence_all.append(endPointPresence)
        velocity_all.append(velocity)

    result = {"intervals": intervals_all,
              "endPointRefine": endPointRefine_all, 
              "endPointPresence": endPointPresence_all, 
              "velocity": velocity_all}
    return result

    
