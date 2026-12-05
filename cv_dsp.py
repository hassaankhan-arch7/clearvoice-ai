"""ClearVoice AI - audio processing functions and the processing pipeline.

Every function works on float32 arrays shaped (channels, samples).
Steps are labelled AI or DSP honestly in the report the pipeline returns.
"""
import time
from dataclasses import dataclass

import librosa
import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d

AI_SR = 48000  # DeepFilterNet works at 48 kHz
# Maximum attenuation the AI is allowed to apply (None = no limit)
STRENGTH_DB = {"Low": 10.0, "Medium": 20.0, "High": None}


@dataclass
class Options:
    trim_start: float = 0.0
    trim_end: float = 0.0            # 0 = until the end
    mono: bool = True
    highpass_hz: int = 0             # 0 = off
    lowpass_hz: int = 0              # 0 = off
    ai_enabled: bool = True
    strength: str = "Medium"
    clarity: float = 0.0             # 0..1 EQ amount
    gate_enabled: bool = False
    gate_threshold_db: float = -45.0
    silence_enabled: bool = False
    silence_top_db: float = 35.0
    silence_min_s: float = 0.6
    silence_keep_s: float = 0.15
    volume_db: float = 0.0
    normalize: str = "off"           # off | peak | loudness
    preserve_sr: bool = True


# ---------------------------------------------------------------- basics
def to_mono(x):
    return x.mean(axis=0, keepdims=True).astype(np.float32) if x.shape[0] > 1 else x


def trim(x, sr, start_s=0.0, end_s=0.0):
    n = x.shape[1]
    a = int(max(0.0, start_s) * sr)
    b = n if end_s <= 0 else min(n, int(end_s * sr))
    if a >= b:
        raise ValueError("Trim range is empty: the start time must be before the end time.")
    return x[:, a:b]


def resample(x, sr_from, sr_to):
    if sr_from == sr_to:
        return x
    y = librosa.resample(x, orig_sr=sr_from, target_sr=sr_to, axis=-1)
    return np.ascontiguousarray(y, dtype=np.float32)


def _fit(y, n):
    """Force length to exactly n samples."""
    if y.shape[1] >= n:
        return y[:, :n]
    return np.pad(y, ((0, 0), (0, n - y.shape[1])))


# ---------------------------------------------------------------- filters
def highpass(x, sr, cutoff_hz, order=4):
    if cutoff_hz <= 0 or cutoff_hz >= sr / 2:
        return x
    sos = signal.butter(order, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def lowpass(x, sr, cutoff_hz, order=4):
    if cutoff_hz <= 0 or cutoff_hz >= sr / 2:
        return x
    sos = signal.butter(order, cutoff_hz, btype="lowpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def _peaking_sos(f0, gain_db, q, sr):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * q)
    cw = np.cos(w0)
    b = np.array([1 + alpha * A, -2 * cw, 1 - alpha * A])
    a = np.array([1 + alpha / A, -2 * cw, 1 - alpha / A])
    return signal.tf2sos(b / a[0], a / a[0])


def voice_clarity(x, sr, amount):
    """Traditional EQ (NOT AI): trim low-mid 'mud' and lift speech presence."""
    if amount <= 0:
        return x
    y = x.astype(np.float64)
    bands = [(300, -2.5 * amount, 1.0), (3200, 4.0 * amount, 1.0)]
    if sr >= 24000:
        bands.append((9000, 2.0 * amount, 0.8))
    for f0, g, q in bands:
        y = signal.sosfilt(_peaking_sos(f0, g, q, sr), y, axis=-1)
    return y.astype(np.float32)


# ---------------------------------------------------------------- gate
def noise_gate(x, sr, threshold_db=-45.0, attack_ms=8, release_ms=150,
               hold_ms=80, reduction_db=-40.0):
    """Traditional noise gate (NOT AI) with smooth attack/release."""
    n = x.shape[1]
    hop = max(1, int(sr * 0.01))
    nfr = int(np.ceil(n / hop))
    if nfr < 3:
        return x
    lvl = np.pad(np.max(np.abs(x), axis=0), (0, nfr * hop - n)).reshape(nfr, hop)
    level_db = 10 * np.log10(np.mean(lvl ** 2, axis=1) + 1e-12)
    is_open = level_db > threshold_db
    # 20 ms look-ahead so word onsets are not clipped
    is_open = is_open | np.r_[is_open[1:], False] | np.r_[is_open[2:], False, False]
    floor = 10 ** (reduction_db / 20)
    a_att = np.exp(-hop / (sr * attack_ms / 1000))
    a_rel = np.exp(-hop / (sr * release_ms / 1000))
    hold_frames = max(1, int(hold_ms / 10))
    gains = np.empty(nfr)
    g, hold = 1.0, 0
    for i in range(nfr):
        if is_open[i]:
            hold, tgt = hold_frames, 1.0
        elif hold > 0:
            hold -= 1
            tgt = 1.0
        else:
            tgt = floor
        c = a_att if tgt > g else a_rel
        g = c * g + (1 - c) * tgt
        gains[i] = g
    centers = (np.arange(nfr) + 0.5) * hop
    env = np.interp(np.arange(n), centers, gains).astype(np.float32)
    return x * env[None, :]


# ---------------------------------------------------------------- VAD / silence
def detect_speech(x, sr, top_db=35.0, min_silence_s=0.6, keep_s=0.15):
    """Energy-based voice activity detection (NOT AI).
    Returns list of (start, end) sample indices of active regions."""
    mono = x.mean(axis=0)
    frame, hop = 2048, 512
    if len(mono) < frame:
        return [(0, len(mono))] if np.max(np.abs(mono)) > 1e-4 else []
    frames = librosa.util.frame(mono, frame_length=frame, hop_length=hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=0)) + 1e-10
    db = 20 * np.log10(rms / (np.percentile(rms, 95) + 1e-10))   # relative to loud speech
    active = db > -top_db
    edges = np.diff(np.r_[0, active.astype(np.int8), 0])
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    iv = [(int(a * hop), int(min(len(mono), (b - 1) * hop + frame))) for a, b in zip(starts, ends)]
    if len(iv) == 0:
        return []
    merged = [list(iv[0])]
    gap = int(min_silence_s * sr)
    for s, e in iv[1:]:
        if s - merged[-1][1] < gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    pad = int(keep_s * sr)
    n = x.shape[1]
    out = []
    for s, e in merged:
        s, e = max(0, s - pad), min(n, e + pad)
        if out and s <= out[-1][1]:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [tuple(v) for v in out]


def remove_silence(x, sr, top_db=35.0, min_silence_s=0.6, keep_s=0.15):
    """Cut long pauses, keeping a short natural gap. Returns (audio, removed_seconds)."""
    iv = detect_speech(x, sr, top_db, min_silence_s, keep_s)
    if not iv:
        return x, 0.0
    fade = max(1, int(0.005 * sr))
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    parts = []
    for s, e in iv:
        seg = x[:, s:e].copy()
        if seg.shape[1] > 2 * fade:
            seg[:, :fade] *= ramp
            seg[:, -fade:] *= ramp[::-1]
        parts.append(seg)
    y = np.concatenate(parts, axis=1)
    return y, (x.shape[1] - y.shape[1]) / sr


# ---------------------------------------------------------------- level
def apply_gain_db(x, db):
    return x if db == 0 else (x * (10 ** (db / 20))).astype(np.float32)


def normalize(x, mode, peak_db=-1.0, rms_target_db=-20.0):
    """peak: scale so loudest sample hits -1 dBFS.
    loudness: bring average level to about -20 dBFS but never clip."""
    peak = float(np.max(np.abs(x)) + 1e-9)
    peak_gain = 10 ** (peak_db / 20) / peak
    if mode == "peak":
        g = peak_gain
    elif mode == "loudness":
        rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-9)
        g = min(10 ** (rms_target_db / 20) / rms, peak_gain)
    else:
        return x
    return (x * g).astype(np.float32)


# ---------------------------------------------------------------- analysis
def _db(v):
    return float(20 * np.log10(max(v, 1e-9)))


def stats(x, sr):
    """Basic statistics. Noise floor is a rough estimate (quietest 10% of frames)."""
    mono = x.mean(axis=0) if x.shape[0] > 1 else x[0]
    frame = max(1, int(0.05 * sr))
    nfr = max(1, len(mono) // frame)
    rms = np.sqrt(np.mean(mono[: nfr * frame].reshape(nfr, frame) ** 2, axis=1) + 1e-12)
    return {
        "Duration (s)": round(x.shape[1] / sr, 2),
        "Peak (dBFS)": round(_db(float(np.max(np.abs(x)))), 1),
        "Average level RMS (dBFS)": round(_db(float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))), 1),
        "Est. noise floor (dBFS)": round(_db(float(np.percentile(rms, 10))), 1),
        "Est. dynamic range (dB)": round(_db(float(np.percentile(rms, 95))) - _db(float(np.percentile(rms, 10))), 1),
        "Clipped samples": int(np.sum(np.abs(x) >= 0.999)),
    }


def envelope(x, sr, points=2500):
    """Min/max envelope for fast waveform plots."""
    mono = x.mean(axis=0) if x.shape[0] > 1 else x[0]
    n = len(mono)
    points = max(1, min(points, n))
    edges = np.linspace(0, n, points + 1, dtype=int)
    mn = np.array([mono[a:b].min() if b > a else 0 for a, b in zip(edges[:-1], edges[1:])])
    mx = np.array([mono[a:b].max() if b > a else 0 for a, b in zip(edges[:-1], edges[1:])])
    t = (edges[:-1] + edges[1:]) / 2 / sr
    return t, mn, mx


# ---------------------------------------------------------------- pipeline
def run_pipeline(x, sr, opts, ai_fn=None, progress=None):
    """Run all enabled steps. `ai_fn(x48, atten_db, progress_cb) -> x48` does the AI step.

    Returns dict(audio, sr, ref, ref_sr, report).
    """
    def say(frac, msg):
        if progress:
            progress(min(max(frac, 0.0), 1.0), msg)

    report = []

    def log(step, kind, detail, t0):
        report.append({"Step": step, "Type": kind, "Detail": detail,
                       "Seconds": round(time.time() - t0, 2)})

    plan = ["trim", "mono", "hp", "lp", "ai", "clarity", "gate", "silence", "gain", "norm"]
    done = {"i": 0}

    def tick(msg):
        say(done["i"] / len(plan), msg)
        done["i"] += 1

    t0 = time.time()
    tick("Trimming")
    if opts.trim_start > 0 or opts.trim_end > 0:
        x = trim(x, sr, opts.trim_start, opts.trim_end)
        log("Trim", "DSP", f"{opts.trim_start:.2f}s to {opts.trim_end or 'end'}", t0)
    tick("Channels")
    if opts.mono and x.shape[0] > 1:
        x = to_mono(x)
    ref = x.copy()

    t0 = time.time()
    tick("High-pass filter")
    if opts.highpass_hz:
        x = highpass(x, sr, opts.highpass_hz)
        log("High-pass filter", "DSP", f"{opts.highpass_hz} Hz", t0)
    t0 = time.time()
    tick("Low-pass filter")
    if opts.lowpass_hz:
        x = lowpass(x, sr, opts.lowpass_hz)
        log("Low-pass filter", "DSP", f"{opts.lowpass_hz} Hz", t0)

    sr_out = sr
    n_before_ai = x.shape[1]
    t0 = time.time()
    tick("AI noise suppression")
    if opts.ai_enabled:
        if ai_fn is None:
            raise RuntimeError("AI model was not loaded.")
        x48 = resample(x, sr, AI_SR)
        base = done["i"] - 1

        def sub(frac, msg):
            say((base + frac) / len(plan), msg)

        y48 = ai_fn(x48, STRENGTH_DB[opts.strength], sub)
        y48 = _fit(y48, x48.shape[1])
        if opts.preserve_sr:
            x = _fit(resample(y48, AI_SR, sr), n_before_ai)
        else:
            x, sr_out = y48, AI_SR
        log("AI noise suppression", "AI", f"DeepFilterNet3, strength {opts.strength}", t0)

    t0 = time.time()
    tick("Voice clarity EQ")
    if opts.clarity > 0:
        x = voice_clarity(x, sr_out, opts.clarity)
        log("Voice clarity EQ", "DSP", f"amount {int(opts.clarity * 100)}%", t0)
    t0 = time.time()
    tick("Noise gate")
    if opts.gate_enabled:
        x = noise_gate(x, sr_out, opts.gate_threshold_db)
        log("Noise gate", "DSP", f"threshold {opts.gate_threshold_db:.0f} dB", t0)
    t0 = time.time()
    tick("Silence removal")
    if opts.silence_enabled:
        x, removed = remove_silence(x, sr_out, opts.silence_top_db, opts.silence_min_s, opts.silence_keep_s)
        log("Silence removal", "DSP", f"removed {removed:.1f}s of pauses (energy-based)", t0)
    t0 = time.time()
    tick("Volume")
    if opts.volume_db:
        x = apply_gain_db(x, opts.volume_db)
        log("Volume", "DSP", f"{opts.volume_db:+.1f} dB", t0)
    t0 = time.time()
    tick("Normalization")
    if opts.normalize != "off":
        x = normalize(x, opts.normalize)
        log("Normalization", "DSP", opts.normalize, t0)
    say(1.0, "Done")
    if not report:
        report.append({"Step": "Format conversion only", "Type": "DSP", "Detail": "no processing", "Seconds": 0.0})
    return {"audio": np.clip(x, -1, 1).astype(np.float32), "sr": sr_out,
            "ref": ref, "ref_sr": sr, "report": report}
