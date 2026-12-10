"""ClearVoice AI - Streamlit interface."""
import hashlib
import io
import os
import re
import shutil
import tempfile
import time
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st
from plotly.subplots import make_subplots

import cv_dsp
import cv_io

st.set_page_config(page_title="ClearVoice AI", page_icon="🎙️", layout="wide",
                   initial_sidebar_state="auto")

WORK_ROOT = Path(os.environ.get("CLEARVOICE_WORKDIR", tempfile.gettempdir())) / "clearvoice_work"
PAGES = ["🏠 Dashboard", "⬆️ Upload & Record", "🎛️ Workspace", "🔍 Compare", "📥 Download Center", "⚙️ About & Settings"]

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.cv-hero {background: linear-gradient(135deg,#1b1450 0%,#2a1d7a 45%,#0e6b8f 100%);
  border-radius: 18px; padding: 28px 32px; margin-bottom: 18px; border: 1px solid #ffffff1a;}
.cv-hero h1 {margin:0; font-size: 2.1rem; color:#fff;}
.cv-hero p {margin:6px 0 0; color:#d6dcff; font-size:1.02rem;}
.cv-card {background:#121829; border:1px solid #232c47; border-radius:14px; padding:16px 18px; margin-bottom:12px;}
.cv-tag {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.75rem; font-weight:600; margin-right:6px;}
.cv-ai {background:#2b1d6e; color:#c9bbff; border:1px solid #6a52ff;}
.cv-dsp {background:#10303a; color:#9fe3f5; border:1px solid #1e8ca8;}
.cv-table {width:100%; border-collapse:collapse; font-size:.9rem;}
.cv-table th {text-align:left; background:#121829; color:#c9d0f0; padding:8px 10px; border-bottom:1px solid #2d3858;}
.cv-table td {padding:7px 10px; border-bottom:1px solid #1c2440;}
div[data-testid="stMetric"] {background:#121829; border:1px solid #232c47; border-radius:14px; padding:12px 16px;}
section[data-testid="stSidebar"] {border-right: 1px solid #232c47;}
.stButton>button, .stDownloadButton>button {border-radius:10px; font-weight:600;}
@media (max-width: 768px) {
  .block-container {padding: 1rem .7rem;}
  .cv-hero {padding: 18px 16px;} .cv-hero h1 {font-size:1.5rem;}
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)



def show_table(df):
    """Plain HTML table (no pyarrow needed, so it works with numpy 1.x)."""
    html = df.to_html(index=False, border=0, classes="cv-table", justify="left")
    st.markdown(f'<div style="overflow-x:auto">{html}</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ state
def init_state():
    ss = st.session_state
    ss.setdefault("sid", uuid.uuid4().hex[:8])
    ss.setdefault("queue", {})       # id -> file info
    ss.setdefault("seen", {})        # uploader file_id -> queue id or error
    ss.setdefault("rejected", {})    # uploader file_id -> (name, message)
    ss.setdefault("results", {})     # id -> result
    ss.setdefault("history", [])
    ss.setdefault("exports", {})
    ss.setdefault("threads", min(4, os.cpu_count() or 2))
    ss.setdefault("chunk_s", 30)
    ss.setdefault("page", PAGES[0])
    defaults = dict(o_ai=True, o_strength="Medium", o_hp=False, o_hp_hz=80, o_lp=False, o_lp_hz=12000,
                    o_clarity=0, o_gate=False, o_gate_db=-45, o_sil=False, o_sil_db=35, o_sil_min=0.6,
                    o_norm="off", o_vol=0, o_trim_s=0.0, o_trim_e=0.0, o_preserve=True, o_stereo=False)
    for k, v in defaults.items():
        ss.setdefault(k, v)


def session_dir():
    d = WORK_ROOT / st.session_state.sid
    d.mkdir(parents=True, exist_ok=True)
    return d


def safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def fmt_dur(s):
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


def nav(page):
    st.session_state["nav_request"] = page
    st.rerun()


def hero(title, subtitle):
    st.markdown(f'<div class="cv-hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ model
@st.cache_resource(show_spinner=False)
def get_model(threads):
    """Load DeepFilterNet3 and expose useful dependency diagnostics."""
    import importlib.metadata as metadata
    import torch

    # Fail early with a useful message if an old DeepFilterNet package is installed.
    try:
        df_version = metadata.version("deepfilternet")
    except metadata.PackageNotFoundError:
        df_version = "not installed"

    if df_version != "0.5.6":
        raise RuntimeError(
            f"Expected deepfilternet==0.5.6, but found {df_version}. "
            "Update requirements.txt and reboot the Streamlit app."
        )

    import cv_ai
    return cv_ai.load_model(threads=threads)


# ------------------------------------------------------------------ ingest
def ingest(name, data, uid=None):
    """Save bytes, validate, add to queue. Returns (ok, message)."""
    ss = st.session_state
    fid = hashlib.md5(data).hexdigest()[:10]
    if fid in ss.queue:
        return True, "already in queue"
    path = session_dir() / f"in_{fid}_{safe(name)}"
    path.write_bytes(data)
    try:
        info = cv_io.validate(path, name)
    except cv_io.AudioError as e:
        path.unlink(missing_ok=True)
        return False, str(e)
    ss.queue[fid] = {"id": fid, "name": name, "path": str(path), **info}
    return True, "added"


def queue_table():
    rows = []
    for q in st.session_state.queue.values():
        rows.append({"File": q["name"], "Size (MB)": round(q["size_mb"], 2), "Duration": fmt_dur(q["duration"]),
                     "Sample rate": f"{q['sample_rate']} Hz", "Bitrate": f"{q['bitrate_kbps']} kbps" if q["bitrate_kbps"] else "n/a",
                     "Channels": q["channels"], "Codec": q["codec"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ options
def current_options():
    s = st.session_state
    return cv_dsp.Options(
        trim_start=float(s.o_trim_s), trim_end=float(s.o_trim_e), mono=not s.o_stereo,
        highpass_hz=int(s.o_hp_hz) if s.o_hp else 0, lowpass_hz=int(s.o_lp_hz) if s.o_lp else 0,
        ai_enabled=bool(s.o_ai), strength=s.o_strength, clarity=s.o_clarity / 100,
        gate_enabled=bool(s.o_gate), gate_threshold_db=float(s.o_gate_db),
        silence_enabled=bool(s.o_sil), silence_top_db=float(s.o_sil_db), silence_min_s=float(s.o_sil_min),
        volume_db=float(s.o_vol), normalize=s.o_norm, preserve_sr=bool(s.o_preserve))


def preset(name):
    s = st.session_state
    base = dict(o_ai=True, o_strength="Medium", o_hp=False, o_lp=False, o_clarity=0, o_gate=False,
                o_sil=False, o_norm="off", o_vol=0)
    cfg = {
        "quick": dict(),
        "podcast": dict(o_strength="Medium", o_hp=True, o_hp_hz=80, o_clarity=40, o_norm="loudness"),
        "max": dict(o_strength="High", o_hp=True, o_hp_hz=90, o_gate=True, o_gate_db=-50, o_norm="peak"),
        "convert": dict(o_ai=False),
    }[name]
    for k, v in {**base, **cfg}.items():
        s[k] = v


# ------------------------------------------------------------------ processing
def process_one(item, opts, bundle, progress):
    import cv_ai
    ss = st.session_state
    t0 = time.time()
    progress(0.02, "Decoding")
    ch = 1 if opts.mono else min(item["channels"], 2)
    x = cv_io.decode(item["path"], item["sample_rate"], ch)
    sr = item["sample_rate"]

    ai_fn = None
    if opts.ai_enabled:
        ai_fn = lambda x48, db, cb: cv_ai.enhance_audio(bundle, x48, db, cb, chunk_s=ss.chunk_s)
    out = cv_dsp.run_pipeline(x, sr, opts, ai_fn, lambda f, m: progress(0.05 + 0.85 * f, m))
    del x

    progress(0.92, "Saving results")
    d = session_dir()
    rid = item["id"]
    wav_path = d / f"enh_{rid}.wav"
    sf.write(str(wav_path), out["audio"].T, out["sr"], subtype="FLOAT", format="WAV")
    prev_o, prev_e = d / f"prev_orig_{rid}.mp3", d / f"prev_enh_{rid}.mp3"
    cv_io.make_preview(out["ref"], out["ref_sr"], prev_o)
    cv_io.make_preview(out["audio"], out["sr"], prev_e)
    elapsed = time.time() - t0
    s_before, s_after = cv_dsp.stats(out["ref"], out["ref_sr"]), cv_dsp.stats(out["audio"], out["sr"])
    result = {
        "id": rid, "name": item["name"], "stem": Path(item["name"]).stem, "wav": str(wav_path),
        "sr": out["sr"], "channels": out["audio"].shape[0], "prev_orig": str(prev_o), "prev_enh": str(prev_e),
        "env_orig": cv_dsp.envelope(out["ref"], out["ref_sr"]), "env_enh": cv_dsp.envelope(out["audio"], out["sr"]),
        "stats_before": s_before, "stats_after": s_after, "report": out["report"],
        "seconds": elapsed, "audio_seconds": out["ref"].shape[1] / out["ref_sr"],
        "model": bundle.name if (bundle and opts.ai_enabled) else "none (no AI used)",
        "finished": datetime.now().strftime("%H:%M:%S"),
    }
    ss.results[rid] = result
    ss.history.append({"Time": result["finished"], "File": item["name"], "Audio (s)": round(result["audio_seconds"], 1),
                       "Processing (s)": round(elapsed, 1),
                       "Speed": f"{result['audio_seconds'] / max(elapsed, 1e-6):.1f}x real-time",
                       "Steps": ", ".join(r["Step"] for r in out["report"])})
    return result


# ------------------------------------------------------------------ plots
def waveform_figure(res):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Original", "Enhanced"))
    for row, key, color in ((1, "env_orig", "#8a93b8"), (2, "env_enh", "#7C5CFF")):
        t, mn, mx = res[key]
        t = np.asarray(t)
        x = np.concatenate([t, t[::-1]])
        y = np.concatenate([mx, np.asarray(mn)[::-1]])
        fig.add_trace(go.Scatter(x=x, y=y, fill="toself", line=dict(width=0.5, color=color),
                                 fillcolor=color, showlegend=False, hoverinfo="skip"), row=row, col=1)
        fig.update_yaxes(range=[-1, 1], row=row, col=1, title_text="Amplitude")
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=40, b=10), template="plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0e1322")
    return fig


def comparison_table(res):
    a, b = res["stats_before"], res["stats_after"]
    rows = []
    for k in a:
        d = b[k] - a[k]
        rows.append({"Metric": k, "Original": a[k], "Enhanced": b[k], "Change": round(d, 2)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ pages
def page_dashboard():
    ss = st.session_state
    hero("🎙️ ClearVoice AI", "AI noise cancellation studio - DeepFilterNet3 speech enhancement running on CPU.")
    done = list(ss.results.values())
    c = st.columns(4)
    c[0].metric("Files in queue", len(ss.queue))
    c[1].metric("Files processed", len(done))
    c[2].metric("Audio processed", f"{sum(r['audio_seconds'] for r in done) / 60:.1f} min")
    tot_p = sum(r["seconds"] for r in done)
    c[3].metric("Avg. speed", f"{sum(r['audio_seconds'] for r in done) / tot_p:.1f}x real-time" if tot_p else "-")
    l, r = st.columns([3, 2])
    with l:
        st.subheader("Quick start")
        st.markdown("1. **Upload & Record** - add one or many files, or record from your microphone.\n"
                    "2. **Workspace** - pick a preset or tune the controls, then press *Process*.\n"
                    "3. **Compare** - listen to before/after, check waveforms and statistics.\n"
                    "4. **Download Center** - export MP3, WAV, FLAC or OGG.")
        b1, b2 = st.columns(2)
        if b1.button("⬆️ Add audio", width="stretch"):
            nav(PAGES[1])
        if b2.button("🎛️ Open workspace", width="stretch"):
            nav(PAGES[2])
    with r:
        st.subheader("System")
        st.markdown(f"- FFmpeg: **{'ready' if cv_io.check_ffmpeg() else 'MISSING'}**\n"
                    f"- AI model: **{'loaded' if ss.get('model_ready') else 'loads on first use'}** (DeepFilterNet3, CPU)\n"
                    f"- Limits: **{cv_io.MAX_FILE_MB} MB**, **{cv_io.MAX_DURATION_MIN} min** per file")
    st.subheader("Recent jobs")
    if ss.history:
        show_table(pd.DataFrame(ss.history[::-1]))
    else:
        st.info("No jobs yet. Add a file to get started.")


def page_upload():
    ss = st.session_state
    hero("⬆️ Upload & Record", "MP3, WAV, FLAC, M4A, OGG and AAC are supported.")
    tab_up, tab_rec = st.tabs(["📁 Upload files", "🎤 Record from microphone"])
    with tab_up:
        files = st.file_uploader("Drag and drop audio files here", type=list(cv_io.SUPPORTED_EXTS),
                                 accept_multiple_files=True, key="uploader",
                                 help=f"Up to {cv_io.MAX_FILE_MB} MB and {cv_io.MAX_DURATION_MIN} minutes per file.")
        for uf in files or []:
            if uf.file_id in ss.seen:
                continue
            with st.spinner(f"Checking {uf.name}..."):
                ok, msg = ingest(uf.name, uf.getvalue())
            ss.seen[uf.file_id] = ok
            if not ok:
                ss.rejected[uf.file_id] = (uf.name, msg)
    with tab_rec:
        with st.expander("🔐 Microphone permission help", expanded=False):
            st.markdown("- Click **Allow** when the browser asks to use your microphone.\n"
                        "- If you clicked *Block*: click the 🔒 icon left of the address bar → *Site settings* → Microphone → **Allow**, then reload.\n"
                        "- Recording needs a secure (HTTPS) link - the Cloudflare link from the launch cell is HTTPS.\n"
                        "- On phones, make sure the browser (not just the app) has microphone access in system settings.")
        st.caption("The built-in recorder supports **Start and Stop**. Pause/Resume is not offered by this browser component, "
                   "so record in short takes if you need pauses.")
        rec = st.audio_input("Record", sample_rate=48000, key="recorder")
        if rec is not None:
            st.audio(rec)
            if st.button("➕ Add this recording to the queue", type="primary"):
                name = f"recording_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
                ok, msg = ingest(name, rec.getvalue())
                st.success(f"Added {name}") if ok else st.error(msg)

    for name, msg in ss.rejected.values():
        st.error(f"**{name}** was not added: {msg}")
    st.subheader(f"Queue ({len(ss.queue)})")
    if ss.queue:
        show_table(queue_table())
        names = {q["id"]: q["name"] for q in ss.queue.values()}
        c1, c2, c3 = st.columns([3, 1, 1])
        sel = c1.multiselect("Remove files", list(names), format_func=names.get, label_visibility="collapsed",
                             placeholder="Select files to remove")
        if c2.button("Remove selected", width="stretch", disabled=not sel):
            for i in sel:
                Path(ss.queue[i]["path"]).unlink(missing_ok=True)
                ss.queue.pop(i, None)
            st.rerun()
        if c3.button("Go to workspace →", type="primary", width="stretch"):
            nav(PAGES[2])
    else:
        st.info("Nothing in the queue yet.")


def option_controls():
    ss = st.session_state
    st.markdown("**Presets**")
    p = st.columns(4)
    p[0].button("✨ Quick clean", on_click=preset, args=("quick",), width="stretch")
    p[1].button("🎧 Podcast voice", on_click=preset, args=("podcast",), width="stretch")
    p[2].button("🔥 Maximum clean", on_click=preset, args=("max",), width="stretch")
    p[3].button("🔁 Convert only", on_click=preset, args=("convert",), width="stretch")

    a, b = st.columns(2)
    with a:
        st.markdown('<span class="cv-tag cv-ai">AI</span> **DeepFilterNet3 neural model**', unsafe_allow_html=True)
        st.toggle("AI noise suppression + speech enhancement", key="o_ai",
                  help="One neural network does both: it separates speech from fan, traffic, keyboard and "
                       "static noise and restores the voice. They are the same model, so there is one switch.")
        st.select_slider("Noise reduction strength", ["Low", "Medium", "High"], key="o_strength",
                         disabled=not ss.o_ai,
                         help="Limits how many dB the AI may remove: Low 10 dB, Medium 20 dB, High unlimited. "
                              "Lower values keep more natural room sound.")
        st.markdown('<span class="cv-tag cv-dsp">DSP - not AI</span> **Traditional filters**', unsafe_allow_html=True)
        h1, h2 = st.columns([1, 2])
        h1.checkbox("High-pass", key="o_hp")
        h2.slider("High-pass cutoff (Hz)", 40, 300, key="o_hp_hz", disabled=not ss.o_hp, label_visibility="collapsed")
        l1, l2 = st.columns([1, 2])
        l1.checkbox("Low-pass", key="o_lp")
        l2.slider("Low-pass cutoff (Hz)", 3000, 20000, step=500, key="o_lp_hz", disabled=not ss.o_lp, label_visibility="collapsed")
        st.slider("Voice clarity (EQ amount %)", 0, 100, key="o_clarity",
                  help="Equalizer: trims muddy low-mids and lifts speech presence. A classic EQ, not AI.")
        g1, g2 = st.columns([1, 2])
        g1.checkbox("Noise gate", key="o_gate")
        g2.slider("Gate threshold (dB)", -80, -20, key="o_gate_db", disabled=not ss.o_gate, label_visibility="collapsed",
                  help="Audio quieter than this is turned down. Raise it to gate more aggressively.")
    with b:
        st.markdown('<span class="cv-tag cv-dsp">DSP</span> **Editing and level**', unsafe_allow_html=True)
        t1, t2 = st.columns(2)
        t1.number_input("Trim start (s)", 0.0, step=0.5, key="o_trim_s")
        t2.number_input("Trim end (s, 0 = end)", 0.0, step=0.5, key="o_trim_e")
        st.checkbox("Remove long silences (energy-based)", key="o_sil",
                    help="Runs after the AI/gate so leftover noise is not mistaken for speech.")
        if ss.o_sil:
            s1, s2 = st.columns(2)
            s1.slider("Silence threshold (dB below speech)", 15, 60, key="o_sil_db")
            s2.slider("Minimum pause to cut (s)", 0.2, 3.0, step=0.1, key="o_sil_min")
        st.slider("Volume (dB)", -20, 20, key="o_vol")
        st.radio("Normalization", ["off", "peak", "loudness"], key="o_norm", horizontal=True,
                 help="peak: loudest point to -1 dBFS. loudness: average level about -20 dBFS without clipping.")
        st.markdown("**Output**")
        st.checkbox("Keep original sample rate", key="o_preserve")
        st.checkbox("Keep stereo (slower; default converts to mono)", key="o_stereo")


def page_workspace():
    ss = st.session_state
    hero("🎛️ Noise Cancellation Workspace", "Choose files, tune the controls, press Process.")
    if not ss.queue:
        st.warning("Your queue is empty.")
        if st.button("Go to Upload & Record"):
            nav(PAGES[1])
        return
    names = {q["id"]: f"{q['name']}  ({fmt_dur(q['duration'])})" for q in ss.queue.values()}
    chosen = st.multiselect("Files to process", list(names), default=list(names), format_func=names.get)
    option_controls()

    with st.expander("🔎 Analyze speech activity (voice activity detection)"):
        if chosen and st.button("Analyze first selected file"):
            with st.spinner("Analyzing..."):
                q = ss.queue[chosen[0]]
                x = cv_io.decode(q["path"], 16000, 1)
                iv = cv_dsp.detect_speech(x, 16000, top_db=float(ss.o_sil_db))
                sp = sum(e - s for s, e in iv) / x.shape[1]
            m = st.columns(3)
            m[0].metric("Speech regions", len(iv))
            m[1].metric("Active audio", f"{sp * 100:.0f}%")
            m[2].metric("Quiet audio", f"{(1 - sp) * 100:.0f}%")
            st.caption("Energy-based detection (louder than the threshold = speech). Works best on clean recordings.")

    st.divider()
    opts = current_options()
    if opts.ai_enabled:
        st.caption("⏱️ CPU processing is typically 0.3x-1x real-time after the first (model download) run.")
    if st.button("🚀 Process", type="primary", width="stretch", disabled=not chosen):
        bundle = None
        if opts.ai_enabled:
            try:
                with st.spinner("Loading DeepFilterNet3 (first run downloads the model)..."):
                    bundle = get_model(ss.threads)
                ss.model_ready = True
            except Exception as e:
                st.error(f"The AI model could not be loaded: {e}")
                if "torch._six" in str(e):
                    st.warning(
                        "This usually means an outdated DeepFilterNet dependency is installed. "
                        "Use the supplied requirements.txt with deepfilternet==0.5.6, "
                        "then clear the app cache and reboot the Streamlit deployment."
                    )
                else:
                    st.info(
                        "Check the deployment logs for the full traceback. "
                        "The AI model is loaded by cv_ai.py, so that file must also be present "
                        "in the repository."
                    )
                return
        overall = st.progress(0.0, text="Starting")
        failures, ok_ids = [], []
        for i, fid in enumerate(chosen):
            item = ss.queue[fid]

            def cb(f, msg, i=i, item=item):
                overall.progress(min((i + f) / len(chosen), 1.0), text=f"{item['name']} - {msg} ({i + 1}/{len(chosen)})")

            try:
                process_one(item, opts, bundle, cb)
                ok_ids.append(fid)
            except MemoryError:
                failures.append((item["name"], "Out of memory. Try a shorter file, mono output, or lower chunk size in Settings."))
            except (cv_io.AudioError, ValueError, RuntimeError) as e:
                failures.append((item["name"], str(e)))
            except Exception as e:  # keep the batch going
                failures.append((item["name"], f"Unexpected error: {type(e).__name__}: {e}"))
        overall.progress(1.0, text="Finished")
        for n, m in failures:
            st.error(f"**{n}** failed: {m}")
        if ok_ids:
            st.success(f"Processed {len(ok_ids)} file(s).")
            ss.compare_id = ok_ids[0]
            c1, c2 = st.columns(2)
            c1.button("🔍 Compare results", on_click=lambda: st.session_state.update(nav_request=PAGES[3]), width="stretch")
            c2.button("📥 Download Center", on_click=lambda: st.session_state.update(nav_request=PAGES[4]), width="stretch")


def page_compare():
    ss = st.session_state
    hero("🔍 Original vs Enhanced", "Listen, look and measure.")
    if not ss.results:
        st.info("Process a file first.")
        return
    names = {r["id"]: r["name"] for r in ss.results.values()}
    ids = list(names)
    idx = ids.index(ss.compare_id) if ss.get("compare_id") in ids else len(ids) - 1
    rid = st.selectbox("Result", ids, index=idx, format_func=names.get)
    res = ss.results[rid]
    m = st.columns(4)
    m[0].metric("Processing time", f"{res['seconds']:.1f} s")
    m[1].metric("Speed", f"{res['audio_seconds'] / max(res['seconds'], 1e-6):.1f}x real-time")
    m[2].metric("Output sample rate", f"{res['sr']} Hz")
    m[3].metric("AI model", "DeepFilterNet3" if "Deep" in res["model"] else "none")
    l, r = st.columns(2)
    with l:
        st.markdown("**🔈 Original**")
        st.audio(Path(res["prev_orig"]).read_bytes(), format="audio/mp3")
    with r:
        st.markdown("**✨ Enhanced**")
        st.audio(Path(res["prev_enh"]).read_bytes(), format="audio/mp3")
    st.plotly_chart(waveform_figure(res), width="stretch")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Audio statistics**")
        show_table(comparison_table(res))
        st.caption("Noise floor and dynamic range are rough estimates from the quietest and loudest frames. "
                   "The players use a 128 kbps MP3 preview; downloads use your chosen quality.")
    with c2:
        st.markdown("**What was applied**")
        show_table(pd.DataFrame(res["report"]))


def export_one(res, fmt, params):
    ss = st.session_state
    key = f"{res['id']}|{fmt}|{sorted(params.items())}"
    if key in ss.exports and Path(ss.exports[key]).exists():
        return ss.exports[key]
    data, sr = sf.read(res["wav"], dtype="float32", always_2d=True)
    out = session_dir() / f"{safe(res['stem'])}_clearvoice_enhanced.{fmt}"
    # unique per parameter set so different qualities don't overwrite each other
    out = out.with_name(f"{out.stem}_{hashlib.md5(key.encode()).hexdigest()[:5]}.{fmt}")
    cv_io.encode(data.T, sr, out, fmt, title=f"{res['stem']} (ClearVoice AI)", **params)
    ss.exports[key] = str(out)
    return str(out)


def friendly_name(res, fmt):
    return f"{safe(res['stem'])}_clearvoice_enhanced.{fmt}"


def page_downloads():
    ss = st.session_state
    hero("📥 Download Center", "Export in the format and quality you need.")
    if not ss.results:
        st.info("Process a file first.")
        return
    c = st.columns(4)
    fmt = c[0].selectbox("Format", ["mp3", "wav", "flac", "ogg"], format_func=str.upper)
    params = {}
    if fmt == "mp3":
        params["mp3_kbps"] = c[1].select_slider("MP3 bitrate (kbps)", [96, 128, 160, 192, 256, 320], value=192)
    elif fmt == "wav":
        params["wav_bits"] = c[1].selectbox("Bit depth", [16, 24])
    elif fmt == "flac":
        params["flac_level"] = c[1].slider("Compression (0 fast - 8 small)", 0, 8, 5)
    else:
        params["ogg_quality"] = c[1].slider("Vorbis quality (0-10)", 0, 10, 5)
    c[2].caption("Sample rate follows your processing choice (original rate kept by default). "
                 "MP3 is limited to 48 kHz and is converted automatically if needed.")
    st.divider()
    for res in list(ss.results.values()):
        a, b, d = st.columns([4, 2, 3])
        a.markdown(f"**{res['name']}**  \n{fmt_dur(res['audio_seconds'])} · {res['sr']} Hz · {res['channels']} ch")
        bkey = f"prep_{res['id']}"
        if b.button(f"Prepare {fmt.upper()}", key=bkey, width="stretch"):
            try:
                with st.spinner("Encoding..."):
                    export_one(res, fmt, params)
            except cv_io.AudioError as e:
                st.error(str(e))
        key = f"{res['id']}|{fmt}|{sorted(params.items())}"
        if key in ss.exports and Path(ss.exports[key]).exists():
            p = Path(ss.exports[key])
            d.download_button(f"⬇️ {friendly_name(res, fmt)} ({p.stat().st_size / 1e6:.1f} MB)", p.read_bytes(),
                              file_name=friendly_name(res, fmt), mime=cv_io.MIME[fmt], key=f"dl_{res['id']}_{fmt}",
                              width="stretch")
    if len(ss.results) > 1:
        st.divider()
        if st.button(f"📦 Prepare ZIP of all files ({fmt.upper()})", width="stretch"):
            buf = io.BytesIO()
            with st.spinner("Encoding all files..."):
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
                    for res in ss.results.values():
                        p = export_one(res, fmt, params)
                        z.write(p, friendly_name(res, fmt))
            ss.zip_bytes, ss.zip_fmt = buf.getvalue(), fmt
        if ss.get("zip_bytes"):
            st.download_button(f"⬇️ Download ZIP ({ss.zip_fmt.upper()}, {len(ss.zip_bytes) / 1e6:.1f} MB)", ss.zip_bytes,
                               file_name="clearvoice_enhanced_batch.zip", mime="application/zip", width="stretch")


def page_about():
    ss = st.session_state
    hero("⚙️ About & Settings", "How ClearVoice AI works, what it cannot do, and runtime options.")
    t1, t2, t3 = st.tabs(["Settings", "How it works", "Limitations"])
    with t1:
        ss.threads = st.slider("CPU threads for the AI model", 1, max(2, os.cpu_count() or 2), ss.threads,
                               help="Applied the next time the model loads. Colab usually has 2 cores.")
        ss.chunk_s = st.slider("AI chunk length (seconds)", 10, 60, ss.chunk_s,
                               help="Long files are processed in chunks with cross-fades to save memory. Lower = less RAM.")
        st.markdown(f"Limits: **{cv_io.MAX_FILE_MB} MB** and **{cv_io.MAX_DURATION_MIN} min** per file "
                    "(edit `MAX_FILE_MB` / `MAX_DURATION_MIN` in `cv_io.py`).")
        if st.button("🧹 Clear my files and results"):
            shutil.rmtree(WORK_ROOT / ss.sid, ignore_errors=True)
            for k in ("queue", "seen", "rejected", "results", "history", "exports"):
                ss[k] = {} if k != "history" else []
            ss.pop("zip_bytes", None)
            st.success("Cleared.")
    with t2:
        st.markdown("""
| Feature | Technology | AI? |
|---|---|---|
| Noise suppression and speech enhancement | DeepFilterNet3 neural network | ✅ Yes |
| Strength Low / Medium / High | Caps how much the AI may attenuate | ✅ (setting of the AI) |
| High-pass / low-pass filters | Butterworth filters (SciPy) | ❌ Traditional DSP |
| Voice clarity | Equalizer bands | ❌ Traditional DSP |
| Noise gate | Level-based gate with attack/release | ❌ Traditional DSP |
| Voice activity / silence removal | Energy threshold | ❌ Traditional DSP |
| Trim, volume, normalization | Arithmetic on samples | ❌ Traditional DSP |
| Format conversion | FFmpeg | ❌ Tool |
""")
        st.caption("Processing order: trim → filters → **AI** → clarity EQ → gate → silence removal → volume → normalization.")
    with t3:
        st.markdown("""
- DeepFilterNet3 is trained for **speech**. It can dull or remove music, singing and sustained non-speech sounds.
- It works best on one dominant voice with steady background noise. **Other people talking** in the background, strong echo/reverb and very low-quality recordings are only partly improved.
- Very aggressive settings can cause faint "watery" artifacts; use *Low* or *Medium* if a voice sounds processed.
- Heavily clipped (distorted) recordings cannot be repaired.
- Runs on the CPU, so long files take time. The model works internally at 48 kHz.
- The noise-floor numbers shown are estimates, not laboratory measurements.
""")


# ------------------------------------------------------------------ main
init_state()
if "nav_request" in st.session_state:
    st.session_state.page = st.session_state.pop("nav_request")
with st.sidebar:
    st.markdown("## 🎙️ ClearVoice AI")
    st.caption("Noise cancellation studio")
    st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    st.caption(f"Queue: {len(st.session_state.queue)} · Results: {len(st.session_state.results)}")
    st.caption("Runs on CPU · DeepFilterNet3")

{PAGES[0]: page_dashboard, PAGES[1]: page_upload, PAGES[2]: page_workspace,
 PAGES[3]: page_compare, PAGES[4]: page_downloads, PAGES[5]: page_about}[st.session_state.page]()
