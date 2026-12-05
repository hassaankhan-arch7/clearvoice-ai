# ClearVoice AI
AI noise-cancellation studio (DeepFilterNet3, CPU) built with Streamlit.

Run locally: `pip install -r requirements.txt` (plus `ffmpeg` installed), then `streamlit run app.py`.
Self-test: `python selftest.py`

Only the noise-suppression step is AI. Filters, gate, EQ and silence removal are classic DSP and labelled so in the app.
Optional limits (Streamlit Cloud -> Settings -> Secrets): `CLEARVOICE_MAX_MB = "50"` and `CLEARVOICE_MAX_MIN = "10"`.
# clearvoice-ai
