"""Music beats from sound alone (no pose): tempo, beats, downbeats and strong beats of a song or of a video's
sound track.

  audio      FFmpeg decodes any audio or video file to mono 22.05 kHz
  onsets     spectral flux of a log-magnitude spectrogram (how much new sound starts in each 23 ms hop)
  tempo      autocorrelation of the onset curve over 70-180 BPM, weighted toward 120 BPM
  beats      dynamic programming (Ellis 2007): beats sit on onsets and keep the tempo's spacing
  downbeats  the phase of every 4th beat with the most onset strength
  strong     beats whose onset strength is in the top quarter: the hits a dance should show
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

SR, HOP, NFFT = 22050, 512, 2048


def load_audio(path: str | Path, max_seconds: float | None = None) -> np.ndarray:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed (brew install ffmpeg)")
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR)]
    if max_seconds:
        cmd += ["-t", str(max_seconds)]
    p = subprocess.run(cmd + ["-f", "f32le", "-"], capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg could not read the sound of {path}: {p.stderr.decode()[-300:]}")
    y = np.frombuffer(p.stdout, np.float32).astype(float)
    if len(y) < SR:
        raise RuntimeError(f"{path} has no sound track (or less than a second of it)")
    return y


def onset_envelope(y: np.ndarray) -> np.ndarray:
    n = 1 + (len(y) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(y[idx] * np.hanning(NFFT), axis=1))
    logs = np.log1p(100 * spec)
    flux = np.maximum(0.0, np.diff(logs, axis=0)).sum(1)
    flux = np.r_[0.0, flux]
    flux = flux - uniform_filter1d(flux, 16)  # take away the slow loudness changes
    flux = np.maximum(flux, 0)
    return flux / (flux.std() + 1e-9)


def tempo(env: np.ndarray, rate: float, lo: float = 70, hi: float = 180, prior: float = 120) -> float:
    e = env - env.mean()
    ac = np.correlate(e, e, "full")[len(e) - 1:]
    lags = np.arange(int(rate * 60 / hi), int(rate * 60 / lo) + 1)
    bpm = 60 * rate / lags
    w = np.exp(-0.5 * (np.log2(bpm / prior) / 0.9) ** 2)
    return float(bpm[np.argmax(ac[lags] * w)])


def track_beats(env: np.ndarray, rate: float, bpm: float, tightness: float = 100.0) -> list[int]:
    period = rate * 60 / bpm
    n = len(env)
    score, back = env.astype(float).copy(), -np.ones(n, int)
    lo, hi = int(round(period / 2)), int(round(2 * period))
    for t in range(lo, n):
        prev = np.arange(max(0, t - hi), t - lo + 1)
        if len(prev) == 0:
            continue
        cand = score[prev] - tightness * np.log((t - prev) / period) ** 2
        k = int(np.argmax(cand))
        score[t] = env[t] + cand[k]
        back[t] = prev[k]
    # end on the best-scoring frame in the last beat period
    t = int(n - 1 - np.argmax(score[::-1][:int(period) + 1]))
    beats = [t]
    while back[t] >= 0:
        t = int(back[t])
        beats.append(t)
    return beats[::-1]


def detect_beats(path: str | Path, max_seconds: float | None = None) -> dict:
    y = load_audio(path, max_seconds)
    env = onset_envelope(y)
    rate = SR / HOP
    bpm = tempo(env, rate)
    beats = track_beats(env, rate, bpm)
    strength = np.array([env[max(0, b - 2):b + 3].max() for b in beats])
    times = [round(b / rate, 3) for b in beats]
    phase = int(np.argmax([strength[p::4].sum() for p in range(4)])) if len(beats) >= 8 else 0
    down = times[phase::4]
    cut = np.percentile(strength, 75) if len(strength) else 0
    strong = [t for t, s in zip(times, strength) if s >= cut]
    # loudness per 2 s, to see where the song builds up or drops
    rms = np.sqrt(uniform_filter1d(y ** 2, SR))
    sections = []
    for s in np.arange(0, len(y) / SR, 2.0):
        a, b = int(s * SR), int(min(len(y), (s + 2) * SR))
        sections.append({"start_s": round(float(s), 1), "loudness": round(float(rms[a:b].mean()), 4)})
    top = max(x["loudness"] for x in sections) or 1.0
    for x in sections:
        x["loudness"] = round(x["loudness"] / top, 2)
    return {"source": str(path), "duration_s": round(len(y) / SR, 2), "bpm": round(bpm, 1),
            "beats_s": times, "downbeats_s": down, "strong_beats_s": strong, "loudness_per_2s": sections}


def save(res: dict, run: Path) -> Path:
    run.mkdir(parents=True, exist_ok=True)
    p = run / "music.json"
    p.write_text(json.dumps(res, indent=1))
    return p
