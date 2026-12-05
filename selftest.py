"""ClearVoice AI self-test. Run:  python selftest.py   (add --no-ai to skip the AI model)"""
import os, sys, tempfile, time
import numpy as np
import soundfile as sf

import cv_io, cv_dsp

USE_AI = "--no-ai" not in sys.argv
results = []


def check(name, cond, extra=""):
    results.append(bool(cond))
    print(("PASS  " if cond else "FAIL  ") + name + (f"  [{extra}]" if extra else ""))


def make_test_signal(sr=44100, secs=12, seed=0):
    """Synthetic 'speech': pulsing harmonic tone with pauses, plus hum and hiss."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * secs)) / sr
    voice = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 8))
    env = (np.sin(2 * np.pi * 3 * t) > 0).astype(float) * ((t % 6) < 3.5)   # pulses + a pause
    clean = 0.25 * voice * env
    noise = 0.02 * rng.standard_normal(len(t)) + 0.01 * np.sin(2 * np.pi * 50 * t)
    return (clean + noise).astype(np.float32)[None, :], clean.astype(np.float32)[None, :]


tmp = tempfile.mkdtemp()
noisy, clean = make_test_signal()
sr = 44100

print("== 1. I/O and formats ==")
check("ffmpeg + ffprobe installed", cv_io.check_ffmpeg())
src = os.path.join(tmp, "noisy.wav")
sf.write(src, noisy.T, sr)
info = cv_io.validate(src, "noisy.wav")
check("validate() reads wav metadata", info["sample_rate"] == sr and info["channels"] == 1, str(info))
for fmt, kw in [("mp3", {"mp3_kbps": 192}), ("wav", {"wav_bits": 24}), ("flac", {}), ("ogg", {"ogg_quality": 5})]:
    out = os.path.join(tmp, f"out.{fmt}")
    cv_io.encode(noisy, sr, out, fmt, **kw)
    i2 = cv_io.probe(out)
    check(f"encode -> {fmt} and read back", abs(i2["duration"] - 12) < 0.3, f"{i2['duration']:.2f}s {i2['codec']}")
    back = cv_io.decode(out, sr, 1)
    check(f"decode {fmt}", back.shape[0] == 1 and abs(back.shape[1] - noisy.shape[1]) < 4000)
for ext in ("m4a", "aac"):                       # inputs we must accept
    out = os.path.join(tmp, f"in.{ext}")
    os.system(f"ffmpeg -v error -y -i {src} -c:a aac {out}")
    check(f"validate .{ext} input", cv_io.validate(out, f"in.{ext}")["duration"] > 11)
check("encode 96 kHz mp3 (auto-resample)", cv_io.encode(np.zeros((1, 96000), np.float32), 96000, os.path.join(tmp, "hi.mp3"), "mp3"))
for bad_name, data in [("bad.mp3", b"this is not audio" * 100), ("empty.wav", b""), ("x.txt", b"hello")]:
    p = os.path.join(tmp, bad_name); open(p, "wb").write(data)
    try:
        cv_io.validate(p, bad_name); ok = False
    except cv_io.AudioError as e:
        ok = True
    check(f"rejects invalid file {bad_name}", ok)
conv = cv_io.convert_file(src, os.path.join(tmp, "conv.flac"), "flac")
check("convert_file wav -> flac", os.path.exists(conv))

print("== 2. DSP functions ==")
check("trim", cv_dsp.trim(noisy, sr, 2, 5).shape[1] == 3 * sr)
try:
    cv_dsp.trim(noisy, sr, 5, 2); ok = False
except ValueError:
    ok = True
check("trim rejects start>=end", ok)
hp = cv_dsp.highpass(noisy, sr, 100)
S = lambda a: np.abs(np.fft.rfft(a[0]))
f = np.fft.rfftfreq(noisy.shape[1], 1 / sr); k50 = np.argmin(abs(f - 50))
check("high-pass removes 50 Hz hum", S(hp)[k50] < 0.2 * S(noisy)[k50])
lp = cv_dsp.lowpass(noisy, sr, 1000)
k5k = np.argmin(abs(f - 5000))
check("low-pass removes 5 kHz", S(lp)[k5k] < 0.1 * S(noisy)[k5k] + 1e-6)
check("voice clarity changes audio, same length", cv_dsp.voice_clarity(noisy, sr, 0.8).shape == noisy.shape
      and not np.allclose(cv_dsp.voice_clarity(noisy, sr, 0.8), noisy))
g = cv_dsp.noise_gate(noisy, sr, -28)
quiet = slice(int(4.2 * sr), int(5.8 * sr))      # the pause
check("noise gate lowers pause level", np.abs(g[0, quiet]).mean() < 0.3 * np.abs(noisy[0, quiet]).mean(),
      f"{np.abs(noisy[0, quiet]).mean():.4f} -> {np.abs(g[0, quiet]).mean():.4f}")
check("noise gate keeps speech", np.abs(g).max() > 0.8 * np.abs(noisy).max())
iv = cv_dsp.detect_speech(noisy, sr, 15)
check("VAD finds speech regions", len(iv) >= 1, f"{len(iv)} regions")
sil, removed = cv_dsp.remove_silence(noisy, sr, 15, 0.5, 0.1)
check("silence removal shortens audio", sil.shape[1] < noisy.shape[1] and removed > 0.5, f"-{removed:.1f}s")
check("volume +6 dB doubles amplitude", abs(cv_dsp.apply_gain_db(noisy * 0.1, 6).max() / (noisy * 0.1).max() - 1.995) < 0.01)
pk = cv_dsp.normalize(noisy * 0.2, "peak")
check("peak normalize to -1 dBFS", abs(20 * np.log10(np.abs(pk).max()) + 1) < 0.05)
ln = cv_dsp.normalize(noisy, "loudness")
check("loudness normalize never clips", np.abs(ln).max() <= 10 ** (-1 / 20) + 1e-4)
st = cv_dsp.stats(noisy, sr)
check("stats() returns values", st["Peak (dBFS)"] < 0 and st["Est. noise floor (dBFS)"] < st["Average level RMS (dBFS)"], str(st))
t, mn, mx = cv_dsp.envelope(noisy, sr, 500)
check("waveform envelope", len(t) == 500 and (mx >= mn).all())

print("== 3. Long-file chunking ==")
import cv_ai
x = np.random.default_rng(1).standard_normal(48000 * 100).astype(np.float32)
y = cv_ai.process_chunked(x, 48000, lambda c: c.copy(), chunk_s=30, overlap_s=1)
check("chunked identity == input (cross-fades sum to 1)", np.allclose(x, y, atol=1e-5))
y2 = cv_ai.process_chunked(x[:48000 * 61 + 7], 48000, lambda c: c * 0.5, chunk_s=30, overlap_s=1)
check("chunked with odd length", np.allclose(x[:48000 * 61 + 7] * 0.5, y2, atol=1e-5))

print("== 4. Full pipeline ==")
bundle = None
if USE_AI:
    t0 = time.time(); bundle = cv_ai.load_model(); print(f"   model loaded in {time.time() - t0:.1f}s ({bundle.name})")
    ai = lambda x48, db, cb: cv_ai.enhance_audio(bundle, x48, db, cb)
else:
    print("   (--no-ai: using a pass-through stand-in ONLY for this test)")
    ai = lambda x48, db, cb: (cb(1.0, "stub"), x48)[1]
stereo = np.concatenate([noisy, noisy * 0.9])
for label, opts in [
    ("AI Medium, defaults", cv_dsp.Options()),
    ("AI High + all DSP", cv_dsp.Options(strength="High", highpass_hz=80, lowpass_hz=12000, clarity=0.5,
                                         gate_enabled=True, silence_enabled=True, volume_db=2, normalize="peak")),
    ("AI Low, keep stereo", cv_dsp.Options(strength="Low", mono=False)),
    ("trim 1-6 s, no AI", cv_dsp.Options(ai_enabled=False, trim_start=1, trim_end=6)),
    ("convert only", cv_dsp.Options(ai_enabled=False)),
    ("AI, 48k output", cv_dsp.Options(preserve_sr=False)),
]:
    prog = []
    r = cv_dsp.run_pipeline(stereo, sr, opts, ai, lambda f, m: prog.append(f))
    a = r["audio"]
    ok = np.isfinite(a).all() and a.shape[1] > 0 and a.dtype == np.float32 and prog[-1] == 1.0 and prog == sorted(prog)
    if opts.preserve_sr and not opts.silence_enabled and opts.trim_end == 0 and opts.trim_start == 0:
        ok = ok and a.shape[1] == stereo.shape[1]
    if not opts.mono:
        ok = ok and a.shape[0] == 2
    check(f"pipeline: {label}", ok, f"{a.shape}, sr={r['sr']}, steps={[s['Step'] for s in r['report']]}")
if USE_AI:
    r = cv_dsp.run_pipeline(noisy, sr, cv_dsp.Options(strength="High"), ai)
    before, after = cv_dsp.stats(noisy, sr), cv_dsp.stats(r["audio"], r["sr"])
    check("AI lowers the estimated noise floor", after["Est. noise floor (dBFS)"] < before["Est. noise floor (dBFS)"],
          f"{before['Est. noise floor (dBFS)']} -> {after['Est. noise floor (dBFS)']} dBFS")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
