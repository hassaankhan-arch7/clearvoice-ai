"""ClearVoice AI - the real AI part: DeepFilterNet3 speech enhancement (CPU).

DeepFilterNet's pip release still imports torchaudio.backend.common, which modern
torchaudio removed. install_shim() adds a tiny stand-in so the import works.
We never use DeepFilterNet's own load/save helpers, so nothing else is needed.
"""
import inspect
import sys
import time
from dataclasses import dataclass
from types import ModuleType

import numpy as np

MODEL_SR = 48000


def install_shim():
    import torchaudio
    try:
        from torchaudio.backend.common import AudioMetaData  # noqa: F401
        return
    except Exception:
        pass

    class AudioMetaData:
        def __init__(self, sample_rate=0, num_frames=0, num_channels=0,
                     bits_per_sample=0, encoding="UNKNOWN"):
            self.sample_rate, self.num_frames, self.num_channels = sample_rate, num_frames, num_channels
            self.bits_per_sample, self.encoding = bits_per_sample, encoding

    backend = ModuleType("torchaudio.backend")
    backend.__path__ = []
    common = ModuleType("torchaudio.backend.common")
    common.AudioMetaData = AudioMetaData
    backend.common = common
    sys.modules["torchaudio.backend"] = backend
    sys.modules["torchaudio.backend.common"] = common
    if not hasattr(torchaudio, "AudioMetaData"):
        torchaudio.AudioMetaData = AudioMetaData


@dataclass
class ModelBundle:
    model: object
    df_state: object
    name: str
    sr: int
    supports_limit: bool
    load_seconds: float


def load_model(threads=None):
    """Download (first time only) and load DeepFilterNet3 on the CPU."""
    import torch
    if threads:
        torch.set_num_threads(int(threads))
    install_shim()
    from df.enhance import enhance, init_df
    t0 = time.time()
    model, df_state, name = init_df()
    model.eval()
    try:
        sr = int(df_state.sr())
    except Exception:
        sr = MODEL_SR
    supports = "atten_lim_db" in inspect.signature(enhance).parameters
    return ModelBundle(model, df_state, str(name or "DeepFilterNet3"), sr, supports, time.time() - t0)


def process_chunked(x, sr, fn, chunk_s=30.0, overlap_s=1.0, progress=None):
    """Run fn over a 1-D signal in overlapping chunks with linear cross-fades.
    Keeps memory low for long recordings. fn must return the same length."""
    n = len(x)
    chunk, ov = int(chunk_s * sr), int(overlap_s * sr)
    if n <= chunk:
        return fn(x)
    out = np.zeros(n, dtype=np.float32)
    step, s = chunk - ov, 0
    while True:
        e = min(s + chunk, n)
        y = fn(x[s:e])
        y = np.pad(y, (0, (e - s) - len(y)))[: e - s]
        w = np.ones(e - s, dtype=np.float32)
        if s > 0:
            w[:ov] = np.linspace(0, 1, ov, dtype=np.float32)
        if e < n:
            w[-ov:] = np.linspace(1, 0, ov, dtype=np.float32)
        out[s:e] += y * w
        if progress:
            progress(e / n)
        if e >= n:
            break
        s += step
    return out


def enhance_audio(bundle, x48, atten_db=None, progress=None, chunk_s=30.0):
    """Enhance float32 (channels, samples) audio that is already at 48 kHz."""
    import torch
    from df.enhance import enhance

    kwargs = {}
    if bundle.supports_limit and atten_db is not None:
        kwargs["atten_lim_db"] = float(atten_db)

    def run(chunk):
        t = torch.from_numpy(np.ascontiguousarray(chunk, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            y = enhance(bundle.model, bundle.df_state, t, **kwargs)
        return y.squeeze(0).cpu().numpy().astype(np.float32)

    chans = x48.shape[0]
    outs = []
    for c in range(chans):
        cb = (lambda f, c=c: progress((c + f) / chans, f"AI enhancing channel {c + 1}/{chans}")) if progress else None
        outs.append(process_chunked(x48[c], MODEL_SR, run, chunk_s=chunk_s, progress=cb))
    return np.stack(outs)
