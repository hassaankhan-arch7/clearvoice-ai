"""ClearVoice AI - file validation, decoding and encoding (FFmpeg based)."""
import json
import os
import shutil
import subprocess

import numpy as np

SUPPORTED_EXTS = ("mp3", "wav", "flac", "m4a", "ogg", "aac")
MAX_FILE_MB = int(os.environ.get("CLEARVOICE_MAX_MB", 200))      # reject uploads bigger than this
MAX_DURATION_MIN = int(os.environ.get("CLEARVOICE_MAX_MIN", 30))  # reject recordings longer than this (protects RAM)

MIME = {"mp3": "audio/mpeg", "wav": "audio/wav", "flac": "audio/flac", "ogg": "audio/ogg"}


class AudioError(Exception):
    """Raised with a human-friendly message when a file cannot be used."""


def check_ffmpeg():
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def probe(path):
    """Read metadata with ffprobe. Raises AudioError for unreadable files."""
    cmd = ["ffprobe", "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", str(path)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        raise AudioError("Reading the file took too long - it may be corrupted.")
    if r.returncode != 0:
        raise AudioError("This file could not be read. It is corrupted or is not a real audio file.")
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError:
        raise AudioError("Could not understand the file metadata.")
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise AudioError("No audio stream found in this file.")
    s, fmt = streams[0], data.get("format", {})
    dur = fmt.get("duration") or s.get("duration")
    br = fmt.get("bit_rate") or s.get("bit_rate")
    return {
        "duration": float(dur) if dur not in (None, "N/A") else 0.0,
        "sample_rate": int(s.get("sample_rate") or 0),
        "channels": int(s.get("channels") or 1),
        "bitrate_kbps": round(int(br) / 1000) if br not in (None, "N/A") else None,
        "codec": s.get("codec_name", "?"),
        "size_mb": os.path.getsize(path) / 1e6,
    }


def validate(path, filename):
    """Check extension, size, readability and duration. Returns info dict."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTS:
        raise AudioError(f"Unsupported file type '.{ext}'. Use: {', '.join(SUPPORTED_EXTS).upper()}.")
    size_mb = os.path.getsize(path) / 1e6
    if size_mb > MAX_FILE_MB:
        raise AudioError(f"File is {size_mb:.0f} MB; the limit is {MAX_FILE_MB} MB.")
    if size_mb == 0:
        raise AudioError("File is empty.")
    info = probe(path)
    if info["sample_rate"] <= 0:
        raise AudioError("Could not detect the sample rate - file may be corrupted.")
    if info["duration"] > MAX_DURATION_MIN * 60:
        raise AudioError(f"Audio is {info['duration']/60:.1f} min; the limit is {MAX_DURATION_MIN} min. "
                         "Trim or split it first.")
    info["ext"] = ext
    return info


def decode(path, sr, channels):
    """Decode any audio file to float32 array shaped (channels, samples) at `sr`."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", str(channels),
           "-ar", str(sr), "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0 or len(r.stdout) < 4 * channels:
        msg = r.stderr.decode("utf-8", "ignore").strip().splitlines()
        raise AudioError("Decoding failed: " + (msg[-1] if msg else "no audio data found."))
    x = np.frombuffer(r.stdout, dtype="<f4")
    x = x[: (len(x) // channels) * channels].reshape(-1, channels).T
    return np.ascontiguousarray(x, dtype=np.float32)


def encode(audio, sr, out_path, fmt, mp3_kbps=192, ogg_quality=5, flac_level=5,
           wav_bits=16, title=None):
    """Encode float32 (channels, samples) audio to mp3/wav/flac/ogg with FFmpeg."""
    fmt = fmt.lower()
    if fmt not in MIME:
        raise AudioError(f"Unsupported output format: {fmt}")
    audio = np.clip(audio, -1.0, 1.0)
    ch = audio.shape[0]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-i", "-"]
    if fmt == "mp3":
        cmd += ["-c:a", "libmp3lame", "-b:a", f"{int(mp3_kbps)}k"]
        if sr > 48000:                      # MP3 only supports up to 48 kHz
            cmd += ["-ar", "48000"]
    elif fmt == "wav":
        cmd += ["-c:a", "pcm_s24le" if wav_bits == 24 else "pcm_s16le"]
    elif fmt == "flac":
        cmd += ["-c:a", "flac", "-compression_level", str(int(flac_level))]
    else:
        cmd += ["-c:a", "libvorbis", "-q:a", str(ogg_quality)]
    if title:
        cmd += ["-metadata", f"title={title}"]
    cmd.append(str(out_path))
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        block = 1 << 20
        for i in range(0, audio.shape[1], block):
            p.stdin.write(np.ascontiguousarray(audio[:, i:i + block].T, dtype="<f4").tobytes())
        p.stdin.close()
    except BrokenPipeError:
        pass
    err = p.stderr.read().decode("utf-8", "ignore")
    if p.wait() != 0:
        raise AudioError("Encoding failed: " + (err.strip().splitlines() or ["unknown error"])[-1])
    return out_path


def convert_file(in_path, out_path, fmt, **kw):
    """Plain format conversion (no processing). Keeps sample rate and channel count."""
    info = probe(in_path)
    ch = min(info["channels"], 2)
    x = decode(in_path, info["sample_rate"], ch)
    return encode(x, info["sample_rate"], out_path, fmt, **kw)


def make_preview(audio, sr, out_path):
    """Small MP3 used by the in-browser players (keeps the page light)."""
    return encode(audio, sr, out_path, "mp3", mp3_kbps=128)
