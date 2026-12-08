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
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root {
 --cv-bg:#080b11; --cv-panel:#101722; --cv-panel2:#141e2b; --cv-line:#253247;
 --cv-text:#f3f6fc; --cv-muted:#91a0b5; --cv-blue:#69a5ff; --cv-blue2:#397fe8;
}
.stApp {background:radial-gradient(ellipse at 72% -12%,rgba(46,105,184,.19),transparent 38%),linear-gradient(180deg,#0a0e16 0%,#080b11 58%);color:var(--cv-text);}
html,body,[class*="css"] {font-family:'DM Sans',sans-serif;}
.block-container {max-width:1280px;padding-top:2.1rem;padding-bottom:4rem;}
h1,h2,h3,h4 {font-family:'Manrope','DM Sans',sans-serif;color:var(--cv-text)!important;letter-spacing:-.045em;}
h2 {font-size:1.35rem!important;font-weight:750!important;} h3 {font-size:1.05rem!important;font-weight:700!important;}
p, label, .stMarkdown {color:#b6c1d1;}
[data-testid="stHeader"] {background:rgba(8,11,17,.72);}
[data-testid="stToolbar"] {right:1rem;}
.cv-hero {position:relative;isolation:isolate;overflow:hidden;display:flex;align-items:center;justify-content:space-between;gap:24px;
 padding:34px 38px;margin:0 0 28px;border:1px solid #263b56;border-radius:22px;
 background:linear-gradient(115deg,rgba(20,34,53,.98),rgba(13,22,35,.96) 62%,rgba(16,35,59,.98));
 box-shadow:0 20px 65px rgba(0,0,0,.22);}
.cv-hero:before {content:"";position:absolute;z-index:-1;width:300px;height:220px;right:-70px;top:-110px;border-radius:50%;background:#3989ff;filter:blur(85px);opacity:.22;}
.cv-hero:after {content:"";position:absolute;z-index:-1;inset:0;background:linear-gradient(90deg,transparent 65%,rgba(93,153,239,.035));pointer-events:none;}
.cv-hero-copy {min-width:0;}
.cv-eyebrow {display:flex;align-items:center;gap:9px;color:#8fbaff;font-size:.69rem;font-weight:800;letter-spacing:.17em;text-transform:uppercase;margin-bottom:12px;}
.cv-eyebrow:before {content:"";width:19px;height:2px;border-radius:2px;background:#68a7ff;}
.cv-hero h1 {font-family:'Manrope',sans-serif;color:#fff!important;font-size:clamp(1.75rem,3vw,2.55rem);font-weight:800;letter-spacing:-.065em;line-height:1.1;margin:0;}
.cv-hero p {color:#a9b9ce;font-size:.96rem;line-height:1.65;margin:11px 0 0;max-width:700px;}
.cv-hero-mark {flex:0 0 auto;width:66px;height:66px;border:1px solid rgba(127,177,245,.25);border-radius:20px;background:linear-gradient(145deg,rgba(91,151,238,.2),rgba(48,92,151,.08));display:grid;place-items:center;color:#9cc6ff;font-size:1.8rem;box-shadow:inset 0 1px rgba(255,255,255,.06);}
.cv-card {background:linear-gradient(145deg,#121b28,#0e151f);border:1px solid #253348;border-radius:17px;padding:20px;margin-bottom:14px;box-shadow:0 10px 30px rgba(0,0,0,.12);transition:all .2s ease;}
.cv-card:hover {border-color:#42638d;transform:translateY(-2px);}
div[data-testid="stMetric"] {background:linear-gradient(145deg,#141f2e,#101722);border:1px solid #26364b;border-radius:16px;padding:17px 19px;box-shadow:0 8px 25px rgba(0,0,0,.12);}
div[data-testid="stMetricLabel"] {color:#94a5bb!important;font-size:.78rem!important;font-weight:600;}
div[data-testid="stMetricValue"] {color:#f5f8ff!important;font-family:'Manrope',sans-serif;font-weight:800;letter-spacing:-.04em;}
div[data-testid="stMetricDelta"] {font-size:.75rem;}
.stButton>button,.stDownloadButton>button {min-height:43px;border:1px solid #30445e;border-radius:11px;background:linear-gradient(145deg,#1a293b,#142033);color:#eaf2ff;font-weight:700;transition:all .18s ease;}
.stButton>button:hover,.stDownloadButton>button:hover {border-color:#70aaff;background:#203650;color:#fff;transform:translateY(-1px);box-shadow:0 7px 20px rgba(47,119,218,.16);}
.stButton>button[kind="primary"] {background:linear-gradient(115deg,#347de8,#559cff);border:1px solid #6caaff;color:white;box-shadow:0 7px 24px rgba(52,125,232,.22);}
.stButton>button[kind="primary"]:hover {background:linear-gradient(115deg,#286bd0,#478cf0);border-color:#91c0ff;}
.stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"],.stMultiSelect div[data-baseweb="select"],.stTextArea textarea {background:#111b28!important;border:1px solid #2a3a50!important;border-radius:10px!important;color:#edf4ff!important;}
.stSlider [data-baseweb="slider"] {color:var(--cv-blue);}
[data-testid="stFileUploader"] {background:linear-gradient(145deg,#111c2a,#0d1622);border:1px dashed #48668b;border-radius:17px;padding:18px;transition:border-color .2s ease;}
[data-testid="stFileUploader"]:hover {border-color:#81b5ff;}
section[data-testid="stSidebar"] {background:linear-gradient(180deg,#0d141f,#090e16);border-right:1px solid #202d3e;}
section[data-testid="stSidebar"]>div {padding-top:1.2rem;}
.cv-brand {padding:8px 8px 20px;margin-bottom:14px;border-bottom:1px solid #243247;}
.cv-brand-row {display:flex;align-items:center;gap:11px;}
.cv-brand-icon {width:40px;height:40px;display:grid;place-items:center;border-radius:13px;background:linear-gradient(145deg,#2c70cf,#193c6d);border:1px solid #5b98e6;color:#fff;font-size:1.2rem;box-shadow:0 6px 20px rgba(42,111,207,.22);}
.cv-brand-name {font-family:'Manrope',sans-serif;font-weight:800;color:#f4f8ff;font-size:1rem;letter-spacing:-.04em;}
.cv-brand-sub {color:#8395ad;font-size:.7rem;margin-top:3px;letter-spacing:.04em;}
.cv-side-label {color:#71849d;font-size:.65rem;font-weight:800;letter-spacing:.16em;text-transform:uppercase;margin:20px 0 8px 8px;}
section[data-testid="stSidebar"] .stRadio [role="radiogroup"] {gap:5px;}
section[data-testid="stSidebar"] .stRadio label {padding:10px 11px;border-radius:10px;border:1px solid transparent;transition:all .18s ease;}
section[data-testid="stSidebar"] .stRadio label:hover {background:#162235;border-color:#263b55;}
section[data-testid="stSidebar"] .stRadio label:has(input:checked) {background:linear-gradient(100deg,rgba(51,119,207,.22),rgba(30,57,91,.16));border:1px solid #345783;}
section[data-testid="stSidebar"] .stRadio label p {color:#b9c7d9;font-weight:600;font-size:.86rem;}
section[data-testid="stSidebar"] .stRadio label:has(input:checked) p {color:#eaf3ff;}
.cv-side-status {margin-top:20px;padding:13px 14px;background:#111b28;border:1px solid #26384e;border-radius:13px;}
.cv-status-line {display:flex;align-items:center;gap:8px;color:#b8c7da;font-size:.76rem;margin:5px 0;}
.cv-status-dot {width:7px;height:7px;border-radius:50%;background:#50d6a0;box-shadow:0 0 10px rgba(80,214,160,.35);}
.stTabs [data-baseweb="tab-list"] {gap:7px;border-bottom:1px solid #27364a;}
.stTabs [data-baseweb="tab"] {background:transparent;border-radius:9px 9px 0 0;color:#9aaac0;padding:10px 15px;font-weight:600;}
.stTabs [aria-selected="true"] {color:#fff!important;border-bottom:2px solid #69a5ff!important;}
.cv-table {width:100%;border-collapse:collapse;font-size:.88rem;background:#101925;border-radius:12px;overflow:hidden;}
.cv-table th {text-align:left;background:#192638;color:#dce9fb;padding:12px;border-bottom:1px solid #30435c;}
.cv-table td {color:#b9c6d7;padding:11px 12px;border-bottom:1px solid #202e40;}
audio {width:100%;border-radius:12px;}
.cv-tag {display:inline-block;padding:4px 11px;border-radius:20px;font-size:.73rem;font-weight:700;margin-right:6px;}
.cv-ai {background:#172d4d;color:#83b5ff;border:1px solid #315b91;}
.cv-dsp {background:#18332f;color:#7ed9bb;border:1px solid #326a5c;}
hr {border-color:#28384d!important;}
details {background:#111a27;border:1px solid #293a50;border-radius:12px;}
.stAlert {border-radius:12px;}
#MainMenu,footer {visibility:hidden;}
@media(max-width:768px) {
 .block-container {padding:1.15rem .8rem 3rem;}
 .cv-hero {padding:24px 20px;border-radius:17px;}
 .cv-hero-mark {width:48px;height:48px;border-radius:14px;font-size:1.35rem;}
 .cv-hero p {font-size:.88rem;}
}

/* CLEARVOICE STUDIO — premium interface layer */
:root {
  color-scheme: dark;
  --cv-bg:#070b12; --cv-panel:#101927; --cv-panel-raised:#152235;
  --cv-border:rgba(139,166,204,.16); --cv-border-hot:rgba(100,164,255,.42);
  --cv-ink:#f4f7ff; --cv-dim:#9aaac0; --cv-blue:#78b4ff;
  --cv-cyan:#67e2df; --cv-violet:#a78bfa;
}
html { scroll-behavior:smooth; }
.stApp {
  background:
    radial-gradient(ellipse at 8% 2%,rgba(47,111,190,.15),transparent 34%),
    radial-gradient(ellipse at 95% 35%,rgba(80,68,170,.10),transparent 31%),
    linear-gradient(145deg,#080d16 0%,#080b12 48%,#0a101a 100%);
  background-attachment:fixed;
}
[data-testid="stAppViewContainer"] { background:transparent; }
[data-testid="stMain"] { background:transparent; }
.block-container { max-width:1440px!important; padding:2rem clamp(1rem,3vw,3.25rem) 5rem!important; }
[data-testid="stHeader"] { background:rgba(7,11,18,.72); backdrop-filter:blur(18px); }
[data-testid="stDecoration"] { background:linear-gradient(90deg,#4d91ef,#7b8cff,#66d9db); height:2px; }
h1,h2,h3,h4 { letter-spacing:-.055em!important; }
h1 { font-size:clamp(2rem,4vw,3.15rem)!important; font-weight:850!important; }
h2 { font-size:1.48rem!important; font-weight:800!important; }
h3 { font-size:1.08rem!important; font-weight:750!important; }
p,li { line-height:1.72; }
[data-testid="stVerticalBlock"] { gap:1rem; }
[data-testid="stHorizontalBlock"] { gap:1rem; align-items:stretch; }
.cv-hero {
  min-height:210px; padding:clamp(27px,4vw,48px)!important; margin:0 0 30px!important;
  border:1px solid rgba(119,170,235,.25)!important; border-radius:27px!important;
  background:
    radial-gradient(circle at 82% 24%,rgba(73,143,255,.23),transparent 27%),
    radial-gradient(circle at 100% 100%,rgba(125,95,240,.16),transparent 36%),
    linear-gradient(116deg,rgba(20,34,55,.98),rgba(11,20,34,.97) 62%,rgba(16,29,49,.98))!important;
  box-shadow:0 25px 80px rgba(0,0,0,.26),inset 0 1px rgba(255,255,255,.055)!important;
}
.cv-hero h1 { font-size:clamp(2rem,4.4vw,3.1rem)!important; }
.cv-hero p { max-width:760px; font-size:1rem; color:#b8c9df!important; }
.cv-hero-mark {
  width:82px!important;height:82px!important;border-radius:25px!important;
  font-size:2.15rem!important; color:#d6eaff!important;
  background:linear-gradient(145deg,rgba(99,165,255,.28),rgba(105,94,220,.16))!important;
  border:1px solid rgba(153,197,255,.38)!important;
  box-shadow:0 12px 38px rgba(52,121,220,.2),inset 0 1px rgba(255,255,255,.16)!important;
  animation:cvFloat 5s ease-in-out infinite;
}
@keyframes cvFloat { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-6px)} }
@keyframes cvGlow { 0%,100%{box-shadow:0 0 0 rgba(87,157,255,0)} 50%{box-shadow:0 0 28px rgba(87,157,255,.13)} }
.cv-card {
  padding:23px!important; border-radius:20px!important;
  background:linear-gradient(145deg,rgba(21,33,51,.94),rgba(13,21,33,.96))!important;
  border:1px solid var(--cv-border)!important;
  box-shadow:0 16px 42px rgba(0,0,0,.17),inset 0 1px rgba(255,255,255,.035)!important;
}
div[data-testid="stMetric"] {
  min-height:118px; padding:20px 21px!important; border-radius:19px!important;
  background:linear-gradient(145deg,rgba(24,39,60,.96),rgba(14,23,36,.98))!important;
  border:1px solid rgba(131,165,211,.19)!important;
  box-shadow:0 14px 35px rgba(0,0,0,.18),inset 0 1px rgba(255,255,255,.045)!important;
  transition:transform .22s ease,border-color .22s ease,box-shadow .22s ease;
}
div[data-testid="stMetric"]:hover { transform:translateY(-3px);border-color:var(--cv-border-hot)!important;box-shadow:0 20px 45px rgba(0,0,0,.24),0 0 24px rgba(71,139,231,.08)!important; }
div[data-testid="stMetricLabel"] { color:#a5b6cd!important;font-size:.75rem!important;text-transform:uppercase;letter-spacing:.09em;font-weight:800!important; }
div[data-testid="stMetricValue"] { font-size:clamp(1.5rem,2.5vw,2.05rem)!important; }
div[data-testid="stMetricDelta"] { font-size:.76rem!important; }
.stButton>button,.stDownloadButton>button {
  min-height:46px!important; padding:.62rem 1.05rem!important; border-radius:13px!important;
  border:1px solid rgba(128,163,211,.25)!important;
  background:linear-gradient(145deg,#1b2b41,#142238)!important;
  color:#eaf3ff!important;font-weight:750!important;letter-spacing:-.01em;
  box-shadow:0 7px 18px rgba(0,0,0,.13),inset 0 1px rgba(255,255,255,.045)!important;
  transition:transform .18s ease,border-color .18s ease,filter .18s ease,box-shadow .18s ease!important;
}
.stButton>button:hover,.stDownloadButton>button:hover {
  transform:translateY(-2px);border-color:rgba(116,177,255,.7)!important;
  filter:brightness(1.12);box-shadow:0 12px 25px rgba(35,103,192,.2)!important;
}
.stButton>button:active,.stDownloadButton>button:active { transform:translateY(0) scale(.985); }
.stButton>button[kind="primary"] {
  background:linear-gradient(110deg,#286fdb 0%,#438fe9 52%,#5876e8 100%)!important;
  border:1px solid rgba(158,204,255,.58)!important;
  box-shadow:0 10px 27px rgba(43,116,219,.28),inset 0 1px rgba(255,255,255,.18)!important;
}
.stButton>button[kind="primary"]:hover { filter:brightness(1.13);box-shadow:0 14px 34px rgba(43,116,219,.36)!important; }
.stTextInput input,.stNumberInput input,.stTextArea textarea,
.stSelectbox div[data-baseweb="select"],.stMultiSelect div[data-baseweb="select"] {
  min-height:44px!important;background:rgba(13,23,37,.92)!important;
  border:1px solid rgba(131,163,207,.23)!important;border-radius:12px!important;
  color:#edf5ff!important;box-shadow:inset 0 1px 3px rgba(0,0,0,.18)!important;
}
.stTextInput input:focus,.stNumberInput input:focus,.stTextArea textarea:focus {
  border-color:#6baeff!important;box-shadow:0 0 0 3px rgba(82,151,239,.13)!important;
}
[data-baseweb="popover"],[data-baseweb="menu"] { background:#142136!important;border:1px solid #30445f!important; }
[data-baseweb="menu"] * { color:#eaf2ff!important; }
.stSlider [data-baseweb="slider"] [role="slider"] { border:3px solid #dcecff!important;box-shadow:0 0 0 5px rgba(91,157,245,.15)!important; }
.stCheckbox label,.stRadio label,.stToggle label { color:#d0dced!important; }
[data-testid="stFileUploader"] {
  padding:25px!important; min-height:190px;
  border:1px dashed rgba(115,170,240,.55)!important;border-radius:20px!important;
  background:
    radial-gradient(ellipse at 50% 0%,rgba(67,133,220,.14),transparent 62%),
    linear-gradient(145deg,rgba(19,34,53,.95),rgba(12,21,34,.96))!important;
  box-shadow:inset 0 1px rgba(255,255,255,.04),0 15px 38px rgba(0,0,0,.15)!important;
  transition:all .2s ease;
}
[data-testid="stFileUploader"]:hover { border-color:#9bc8ff!important;background-color:#172a42!important;box-shadow:0 0 0 4px rgba(85,151,235,.08)!important; }
[data-testid="stFileUploaderDropzone"] { background:transparent!important;border:0!important; }
[data-testid="stFileUploaderDropzoneInstructions"] { color:#d9e7f8!important; }
section[data-testid="stSidebar"] {
  background:
    radial-gradient(ellipse at 20% 0%,rgba(48,101,170,.15),transparent 38%),
    linear-gradient(180deg,#0d1725 0%,#090f19 100%)!important;
  border-right:1px solid rgba(125,157,198,.17)!important;
}
section[data-testid="stSidebar"]>div { padding:1.25rem .9rem 2rem!important; }
.cv-brand { padding:13px 9px 23px!important;margin-bottom:16px!important;border-bottom:1px solid rgba(130,163,207,.17)!important; }
.cv-brand-icon { width:45px!important;height:45px!important;border-radius:15px!important;background:linear-gradient(145deg,#428fe9,#4e5fcb)!important;border:1px solid rgba(163,203,255,.55)!important;box-shadow:0 9px 25px rgba(49,115,213,.3)!important; }
.cv-brand-name { font-size:1.08rem!important;letter-spacing:-.055em!important; }
.cv-brand-sub { letter-spacing:.12em!important;font-size:.61rem!important; }
.cv-side-label { color:#7188a7!important;font-size:.63rem!important;letter-spacing:.19em!important; }
section[data-testid="stSidebar"] .stRadio [role="radiogroup"] { gap:7px!important; }
section[data-testid="stSidebar"] .stRadio label {
  padding:11px 12px!important;border-radius:12px!important;border:1px solid transparent!important;
  background:rgba(255,255,255,0)!important;transition:all .18s ease!important;
}
section[data-testid="stSidebar"] .stRadio label:hover { background:rgba(79,130,194,.12)!important;border-color:rgba(112,157,216,.2)!important;transform:translateX(2px); }
section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
  background:linear-gradient(100deg,rgba(57,123,207,.27),rgba(44,72,120,.15))!important;
  border-color:rgba(104,165,242,.37)!important;box-shadow:inset 3px 0 #72b0ff,0 7px 18px rgba(0,0,0,.12)!important;
}
section[data-testid="stSidebar"] .stRadio label p { font-size:.84rem!important;font-weight:650!important; }
.cv-side-status { margin-top:24px!important;padding:16px!important;border-radius:15px!important;background:linear-gradient(145deg,rgba(21,35,53,.95),rgba(13,22,34,.95))!important;border:1px solid rgba(129,162,204,.19)!important; }
.cv-status-dot { background:#4fe0ad!important;box-shadow:0 0 12px rgba(79,224,173,.65)!important; }
.stTabs [data-baseweb="tab-list"] { gap:8px!important;border-bottom:1px solid rgba(135,164,205,.2)!important;padding-bottom:7px; }
.stTabs [data-baseweb="tab"] { padding:11px 16px!important;border-radius:11px!important;background:rgba(20,33,51,.55)!important;color:#9aacc4!important;font-weight:700!important; }
.stTabs [aria-selected="true"] { color:#f5f9ff!important;background:rgba(62,119,192,.2)!important;border:1px solid rgba(115,170,242,.3)!important; }
.stProgress>div>div { background:linear-gradient(90deg,#438ce8,#6b9eff,#68d7d1)!important; }
.stProgress>div { background:#1a2a40!important;border-radius:20px!important; }
[data-testid="stExpander"] { border:1px solid rgba(130,163,207,.2)!important;border-radius:15px!important;background:rgba(16,27,42,.68)!important;overflow:hidden; }
[data-testid="stExpander"] summary { padding:13px 16px!important;color:#dce9fa!important;font-weight:700!important; }
[data-testid="stAlert"] { border-radius:14px!important;border:1px solid rgba(128,164,211,.2)!important;background:rgba(20,33,51,.82)!important; }
[data-testid="stAudio"] { padding:10px!important;border:1px solid rgba(127,161,207,.2)!important;border-radius:14px!important;background:rgba(15,25,39,.88)!important; }
audio { filter:contrast(1.04); }
.cv-table { border:1px solid rgba(128,160,204,.17);border-radius:14px!important; }
.cv-table th { background:linear-gradient(90deg,#1d304a,#1a2940)!important;color:#eaf3ff!important;font-size:.72rem;text-transform:uppercase;letter-spacing:.08em; }
.cv-table td { background:rgba(15,25,39,.85); }
.cv-table tr:hover td { background:rgba(40,67,101,.55); }
.stPlotlyChart { padding:12px!important;border:1px solid rgba(127,161,207,.17)!important;border-radius:18px!important;background:rgba(13,22,35,.62)!important; }
[data-testid="stDataFrame"],[data-testid="stTable"] { border:1px solid rgba(127,161,207,.17)!important;border-radius:14px!important;overflow:hidden; }
.cv-tag { padding:5px 10px!important;border-radius:8px!important;letter-spacing:.07em;font-size:.65rem!important;text-transform:uppercase; }
.cv-ai { background:rgba(45,112,195,.18)!important;border-color:rgba(96,160,235,.35)!important; }
.cv-dsp { background:rgba(35,133,111,.16)!important;border-color:rgba(91,194,162,.3)!important; }
hr { border-color:rgba(130,162,205,.18)!important;margin:1.5rem 0!important; }
#MainMenu,footer { visibility:hidden; }
@media(max-width:900px) {
  .block-container { padding:1.35rem 1rem 3rem!important; }
  .cv-hero { min-height:unset;padding:27px 23px!important; }
  .cv-hero-mark { width:58px!important;height:58px!important;border-radius:18px!important; }
}
@media(max-width:640px) {
  .block-container { padding:.9rem .75rem 2.5rem!important; }
  .cv-hero { display:block!important;padding:23px 19px!important;border-radius:19px!important; }
  .cv-hero-mark { display:none!important; }
  .cv-hero h1 { font-size:1.85rem!important; }
  .cv-hero p { font-size:.87rem!important; }
  div[data-testid="stMetric"] { min-height:95px;padding:14px!important; }
  div[data-testid="stMetricValue"] { font-size:1.35rem!important; }
  .stButton>button,.stDownloadButton>button { width:100%; }
}
@media(prefers-reduced-motion:reduce) {
  *,*::before,*::after { animation-duration:.01ms!important;transition-duration:.01ms!important;scroll-behavior:auto!important; }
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
    st.markdown(
        f'<section class="cv-hero"><div class="cv-hero-copy">'
        f'<div class="cv-eyebrow">CLEARVOICE AI · AUDIO STUDIO</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>'
        f'<div class="cv-hero-mark">♫</div></section>',
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ model
@st.cache_resource(show_spinner=False)
def get_model(threads):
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
                st.info("Recovery: run the verification cell in the notebook, or untick *AI noise suppression* "
                        "to use only the traditional filters.")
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
    st.markdown(
        '<div class="cv-brand"><div class="cv-brand-row">'
        '<div class="cv-brand-icon">♫</div><div><div class="cv-brand-name">ClearVoice AI</div>'
        '<div class="cv-brand-sub">INTELLIGENT AUDIO STUDIO</div></div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="cv-side-label">WORKSPACE</div>', unsafe_allow_html=True)
    st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
    st.markdown(
        f'<div class="cv-side-status"><div class="cv-side-label" style="margin:0 0 9px">SESSION STATUS</div>'
        f'<div class="cv-status-line"><span class="cv-status-dot"></span> Audio engine ready</div>'
        f'<div class="cv-status-line">Queue <strong style="color:#edf4ff;margin-left:auto">{len(st.session_state.queue)}</strong></div>'
        f'<div class="cv-status-line">Completed <strong style="color:#edf4ff;margin-left:auto">{len(st.session_state.results)}</strong></div>'
        f'<div class="cv-status-line">Processing · CPU / DeepFilterNet3</div></div>',
        unsafe_allow_html=True,
    )

{PAGES[0]: page_dashboard, PAGES[1]: page_upload, PAGES[2]: page_workspace,
 PAGES[3]: page_compare, PAGES[4]: page_downloads, PAGES[5]: page_about}[st.session_state.page]()
